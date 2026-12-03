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
