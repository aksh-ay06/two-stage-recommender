"""Serving tests on a tiny synthetic model with the real artifact layout (no download needed).

The parity test is the important one: the features the ranker sees online (built from Feast)
must equal the features it was trained on (built by the offline FeatureStore).
"""
import numpy as np
import pytest

pytest.importorskip("feast")

from fastapi.testclient import TestClient  # noqa: E402

from recsys.features import FeatureStore  # noqa: E402
from serving.build_artifacts import build_synthetic  # noqa: E402
from serving.recommender import Recommender  # noqa: E402
from serving.synthetic import make_dataset  # noqa: E402

N_USERS, N_ITEMS = 60, 120


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    build_synthetic(out, N_USERS, N_ITEMS, seed=0)
    return out


@pytest.fixture(scope="module")
def rec(artifacts):
    return Recommender(artifacts)


@pytest.fixture(scope="module")
def ds():
    return make_dataset(N_USERS, N_ITEMS, seed=0)


def test_online_features_match_training_features(rec, ds):
    fs = FeatureStore(ds, ds.interactions, rec.items.V)
    items = np.arange(N_ITEMS)
    rng = np.random.default_rng(1)
    extra = {k: rng.random(N_ITEMS).astype(np.float32) for k in ("tt_score", "tt_rank", "ease_score", "ease_rank")}
    for user in (0, 13, N_USERS - 1):
        offline = fs.transform(np.full(N_ITEMS, user), items, extra)
        online = rec.pair_features(rec.user_features(user), items, extra)
        cols = [c for c in offline.columns if c != "user"]
        np.testing.assert_array_equal(offline[cols].to_numpy(float), online[cols].to_numpy(float))


def test_recommendations_are_unseen_unique_and_sorted(rec, ds):
    seen = ds.interactions.groupby("user").item.apply(set)
    for user in range(0, N_USERS, 7):
        r = rec.recommend(user, n=10)
        assert r.source == "two-stage"
        assert len(r.items) == 10 and len(set(r.items.tolist())) == 10
        assert not set(r.items.tolist()) & seen[user]
        assert np.all(np.diff(r.scores) <= 0)
        assert r.n_candidates >= 10


def test_unknown_user_gets_popular_fallback(rec):
    r = rec.recommend(N_USERS + 5, n=5)
    assert r.source == "popular"
    assert r.items.tolist() == rec.popular[:5].tolist()


def test_api(artifacts, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts))
    from serving.app import app

    with TestClient(app) as client:
        assert client.get("/healthz").json()["status"] == "ok"

        body = client.get("/recommend/3", params={"n": 7}).json()
        assert body["source"] == "two-stage" and len(body["items"]) == 7
        assert {"features", "user_tower", "retrieval", "transform", "ranker", "total"} <= set(body["timings_ms"])

        assert client.get(f"/recommend/{N_USERS + 1}").json()["source"] == "popular"
        assert client.get("/recommend/3", params={"n": 0}).status_code == 422
        assert "recommend_stage_seconds" in client.get("/metrics").text


def test_concurrent_requests_do_not_share_feast_connections(rec):
    """FastAPI serves sync endpoints from a thread pool; the SQLite online store must cope."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda u: rec.recommend(u % N_USERS, n=5), range(200)))
    assert all(r.source == "two-stage" and len(r.items) == 5 for r in results)


# ---------------------------------------------------------------------------- failure handling
# Each test injects one fault and checks the service degrades to the popularity fallback with
# the right reason, or refuses to start, instead of returning 500s or confident garbage.
import json  # noqa: E402
import shutil  # noqa: E402
import sqlite3  # noqa: E402
import time  # noqa: E402

from serving import build_artifacts  # noqa: E402

REAL_STORE = Recommender.store


class _Wrapped:
    """A Feast client whose online reads can fail, stall or return altered rows."""

    def __init__(self, inner, mutate=None, fail=None, delay=0.0):
        self.inner, self.mutate, self.fail, self.delay = inner, mutate, fail, delay

    def get_online_features(self, features, entity_rows):
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise self.fail
        resp = self.inner.get_online_features(features=features, entity_rows=entity_rows)
        if self.mutate is None:
            return resp
        d = resp.to_dict()
        self.mutate(d)
        return type("Resp", (), {"to_dict": lambda _self: d})()


def _inject(monkeypatch, **kw):
    monkeypatch.setattr(Recommender, "store", property(lambda self: _Wrapped(REAL_STORE.fget(self), **kw)))


def _copy(artifacts, tmp_path):
    out = tmp_path / "artifacts"
    shutil.copytree(artifacts, out)
    return out


def _wipe_online_store(artifacts):
    con = sqlite3.connect(artifacts / "feature_repo" / "data" / "online_store.db")
    for (table,) in list(con.execute("select name from sqlite_master where type='table'")):
        con.execute(f"DELETE FROM {table}")
    con.commit()
    con.close()


@pytest.mark.parametrize(("fault", "reason"), [
    ({"fail": ConnectionError("redis down")}, "feature_store_error"),
    ({"mutate": lambda d: d["history_items"][0].append(10**6)}, "invalid_features"),
    ({"mutate": lambda d: d["u_genre"].__setitem__(0, [float("nan")] * len(d["u_genre"][0]))}, "invalid_features"),
    ({"mutate": lambda d: d.__setitem__("u_mean", [None])}, "invalid_features"),
    ({"mutate": lambda d: d.__setitem__("build_id", ["some-other-build"])}, "stale_features"),
])
def test_bad_feature_store_falls_back_with_reason(rec, monkeypatch, fault, reason):
    _inject(monkeypatch, **fault)
    r = rec.recommend(3, n=5)
    assert (r.source, r.reason) == ("fallback", reason)
    assert r.items.tolist() == rec.popular[:5].tolist()
    ok, detail = rec.ready()
    assert not ok and reason in detail


def test_slow_feature_store_hits_the_deadline(artifacts):
    rec = Recommender(artifacts, feature_timeout_ms=50, feature_pool=2)
    rec.user_features = lambda u: time.sleep(1.0)
    t = time.perf_counter()
    r = rec.recommend(3, n=5)
    assert (r.source, r.reason) == ("fallback", "feature_timeout")
    assert time.perf_counter() - t < 0.5


def test_ranking_error_falls_back(rec, monkeypatch):
    def boom(*a, **k):
        raise ValueError("bad model")
    monkeypatch.setattr(rec.booster, "predict", boom)
    r = rec.recommend(3, n=5)
    assert (r.source, r.reason) == ("fallback", "ranking_error")


def test_store_emptied_after_startup_is_a_fallback_not_cold_start(artifacts, tmp_path):
    out = _copy(artifacts, tmp_path)
    rec = Recommender(out, feature_pool=2)
    _wipe_online_store(out)
    r = rec.recommend(3, n=5)
    assert (r.source, r.reason) == ("fallback", "missing_features")
    assert rec.ready()[0] is False


def test_refuses_to_start_on_an_empty_store(artifacts, tmp_path):
    out = _copy(artifacts, tmp_path)
    _wipe_online_store(out)
    with pytest.raises(RuntimeError, match="materialized"):
        Recommender(out, feature_pool=2)


def test_refuses_to_start_when_features_come_from_another_build(artifacts, tmp_path):
    out = _copy(artifacts, tmp_path)
    meta = json.loads((out / "meta.json").read_text())
    meta["build_id"] = "a-different-build"
    (out / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="build"):
        Recommender(out, feature_pool=2)


def test_api_degrades_and_reports_it(artifacts, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts))
    from serving.app import app

    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 200
        _inject(monkeypatch, fail=ConnectionError("redis down"))
        r = client.get("/recommend/3", params={"n": 5})
        assert r.status_code == 200
        assert (r.json()["source"], r.json()["fallback_reason"]) == ("fallback", "feature_store_error")
        assert client.get("/readyz").status_code == 503
        assert client.get("/healthz").status_code == 200  # liveness must not restart on a store outage
        m = client.get("/metrics").text
        assert 'recommend_fallbacks_total{reason="feature_store_error"}' in m
        assert 'http_responses_total{route="readyz",status="5xx"}' in m


def test_failed_build_leaves_previous_artifacts_intact(artifacts, tmp_path, monkeypatch):
    out = _copy(artifacts, tmp_path)
    before = (out / "meta.json").read_text()

    def crash(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(build_artifacts, "feature_frames", crash)
    with pytest.raises(OSError, match="disk full"):
        build_artifacts.build_synthetic(out, N_USERS, N_ITEMS, seed=1)
    assert (out / "meta.json").read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == ["artifacts"]
