"""The online path: one request = one user, from Feast features to a ranked list.

    user features (Feast online store) -> user tower -> two-tower top-k  UNION  EASE top-k
    -> pair features (the training-time FeatureStore.transform) -> LightGBM LambdaRank -> top n

Item-side data (embeddings, statistics, EASE weights) is loaded once at startup.

Failure policy. A recommendation row should never be the reason a page fails, so every
request returns a list:

* ``two-stage``  the normal path.
* ``popular``    cold start: a user id the model has never seen, or a user with no history.
* ``fallback``   the personalised path could not run. ``reason`` says why: the feature store
                 errored, missed its deadline, returned no row, returned a row that fails
                 validation, or returned a row from a different build; or ranking raised.

Fallbacks are counted by reason in Prometheus, so degradation is visible rather than silent.
Problems that make the whole instance unusable (missing or mismatched item features, a ranker
that expects features the transform does not produce) fail at startup instead.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from recsys.data import GENRES, Dataset
from recsys.features import FeatureStore
from recsys.two_tower import TwoTower, TwoTowerConfig

from .build_artifacts import load_booster
from .features_repo import ITEM_FEATURES, USER_FEATURES

log = logging.getLogger("recommender")

USER_SCALARS = ("u_cnt", "u_mean", "u_last_ts", "u_year", "u_logpop")


def _arr(values, dtype) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=dtype)


class FeatureError(Exception):
    """The personalised path cannot run for this request; ``reason`` is the metric label."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass
class Recommendation:
    user_id: int
    items: np.ndarray
    scores: np.ndarray
    source: str                       # "two-stage", "popular" (cold start) or "fallback"
    n_candidates: int = 0
    timings_ms: dict = field(default_factory=dict)
    reason: str | None = None         # why a fallback happened


class Recommender:
    def __init__(self, artifacts: Path, feast_yaml: str | None = None, threads: int = 1,
                 feature_timeout_ms: float | None = None, feature_pool: int | None = None):
        torch.set_num_threads(threads)
        self.dir = Path(artifacts)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.build_id = self.meta.get("build_id")
        self._feast_yaml = feast_yaml or os.environ.get("FEAST_YAML")
        self._local = threading.local()
        # Feature reads run on a small, separate pool with a deadline. A slow or hung store then
        # costs at most `feature_timeout` per request and ties up at most `feature_pool` threads,
        # instead of every API thread.
        self.feature_timeout = (feature_timeout_ms or float(os.environ.get("FEATURE_TIMEOUT_MS", 100))) / 1e3
        self._pool_size = feature_pool or int(os.environ.get("FEATURE_POOL", 8))
        self._pool = ThreadPoolExecutor(max_workers=self._pool_size, thread_name_prefix="feast")

        cfg = TwoTowerConfig(**json.loads((self.dir / "model_config.json").read_text()))
        self.cfg = cfg
        self.model = TwoTower(self._dataset_shell(), cfg)
        self.model.load_state_dict(torch.load(self.dir / "model.pt"))
        self.model.eval()
        self.booster = load_booster(self.dir / "ranker.txt")
        self.feature_names = self.booster.feature_name()
        self.B = np.load(self.dir / "ease_B.npy")
        self.k = int(self.meta["candidates_per_source"])
        self.multi = bool(self.meta["multi_source"])
        self.n_users, self.n_items = int(self.meta["n_users"]), int(self.meta["n_items"])
        self.popular = np.asarray(self.meta["popular_items"], dtype=np.int64)
        self.titles = pd.read_parquet(self.dir / "items.parquet").title.to_numpy()
        self._load_item_features()
        self.probe_user = self._self_check()
        self._warm_pool()

    # ------------------------------------------------------------------ startup
    @property
    def store(self):
        """One Feast client per thread: the SQLite online store keeps a connection that must not be
        shared across threads."""
        store = getattr(self._local, "store", None)
        if store is None:
            from feast import FeatureStore as FeastStore

            repo = self.dir / "feature_repo"
            yaml = self._feast_yaml
            store = FeastStore(repo_path=str(repo), fs_yaml_file=repo / yaml if yaml else None)
            self._local.store = store
        return store

    def _dataset_shell(self) -> Dataset:
        """TwoTower only needs shapes and the static side features it stores as buffers."""
        users = pd.read_parquet(self.dir / "users.parquet").set_index("user_id")
        items = pd.read_parquet(self.dir / "item_attrs.parquet").set_index("item_id")
        return Dataset(pd.DataFrame(), users, items, len(users), len(items))

    def _load_item_features(self) -> None:
        rows = [{"item_id": i} for i in range(self.n_items)]
        f = self.store.get_online_features(features=ITEM_FEATURES, entity_rows=rows).to_dict()
        missing = sum(v is None for v in f["i_vec"])
        if missing:
            raise RuntimeError(f"online store has no item features for {missing}/{self.n_items} items: "
                               "was the feature repo materialized?")
        builds = set(f["build_id"])
        if builds != {self.build_id}:
            raise RuntimeError(f"item features come from build(s) {sorted(map(str, builds))}, "
                               f"model is build {self.build_id}: re-run materialize for this image")
        V = np.asarray(f["i_vec"], dtype=np.float32)
        G = np.asarray(f["i_genres"], dtype=np.float32)
        if V.shape != (self.n_items, self.cfg.dim) or not np.isfinite(V).all():
            raise RuntimeError(f"item embeddings have shape {V.shape} or non-finite values; "
                               f"expected ({self.n_items}, {self.cfg.dim})")
        if G.shape != (self.n_items, len(GENRES)):
            raise RuntimeError(f"item genres have shape {G.shape}, expected ({self.n_items}, {len(GENRES)})")
        self.items = SimpleNamespace(
            log_pop=_arr(f["i_log_pop"], np.float32),
            log_pop_recent=_arr(f["i_log_pop_recent"], np.float64),
            item_mean=_arr(f["i_mean"], np.float64),
            item_first_ts=_arr(f["i_first_ts"], np.float64),
            year=_arr(f["i_year"], np.float64),
            V=V,
            G=G,
        )

    def _self_check(self, tries: int = 50) -> int:
        """Run the full personalised path once before taking traffic. This catches a ranker that
        expects features the transform does not produce at startup, not on the first request.
        Returns a user id with valid features, which readiness checks then re-read."""
        for u in range(min(tries, self.n_users)):
            try:
                uf = self.user_features(u)
            except FeatureError:
                continue
            if uf is None:
                continue
            feats = self._candidates_and_features(u, uf)[1]
            missing = sorted(set(self.feature_names) - set(feats.columns))
            if missing:
                raise RuntimeError(f"ranker expects features the transform does not produce: {missing}")
            return u
        raise RuntimeError(f"none of the first {tries} users has valid online features")

    def _warm_pool(self) -> None:
        """Give every feature thread its Feast client now: creating one takes far longer than the
        request deadline, so a cold thread would turn the first requests into fallbacks."""
        barrier = threading.Barrier(self._pool_size)

        def touch(_):
            barrier.wait(timeout=120)  # holds each task on its own thread
            self.user_features(self.probe_user)

        list(self._pool.map(touch, range(self._pool_size)))

    def ready(self) -> tuple[bool, str]:
        """Readiness: can this instance serve personalised results right now?"""
        try:
            self._features_with_deadline(self.probe_user)
            return True, "ok"
        except FeatureError as e:
            return False, str(e)

    # ------------------------------------------------------------------ features
    def user_features(self, user_id: int) -> dict | None:
        """One validated online row. ``None`` means a genuine cold start (no history);
        anything wrong with the store or the row raises ``FeatureError``."""
        try:
            f = self.store.get_online_features(features=USER_FEATURES,
                                               entity_rows=[{"user_id": user_id}]).to_dict()
        except Exception as e:  # any client or connection error from the online store
            raise FeatureError("feature_store_error", f"{type(e).__name__}: {e}") from e
        uf = {k: v[0] for k, v in f.items()}
        if uf["u_gender"] is None:  # every known user has a row, with or without history
            raise FeatureError("missing_features", f"no online row for user {user_id}")
        if uf["build_id"] != self.build_id:
            raise FeatureError("stale_features", f"row from build {uf['build_id']}, model is {self.build_id}")
        if not uf["history_items"]:
            return None
        self._validate(uf)
        return uf

    def _validate(self, uf: dict) -> None:
        hist = np.asarray(uf["history_items"], dtype=np.int64)
        if hist.min() < 0 or hist.max() >= self.n_items:
            raise FeatureError("invalid_features", "history_items out of range")
        recent = np.asarray(uf["recent_items"], dtype=np.int64)
        if recent.min() < -1 or recent.max() >= self.n_items:
            raise FeatureError("invalid_features", "recent_items out of range")
        genre = np.asarray(uf["u_genre"], dtype=np.float64)
        if genre.shape != (len(GENRES),) or not np.isfinite(genre).all():
            raise FeatureError("invalid_features", "u_genre malformed")
        for k in USER_SCALARS:
            if uf[k] is None or not math.isfinite(uf[k]):
                raise FeatureError("invalid_features", f"{k} missing")

    def _features_with_deadline(self, user_id: int) -> dict | None:
        fut = self._pool.submit(self.user_features, user_id)
        try:
            return fut.result(timeout=self.feature_timeout)
        except FutureTimeout:
            fut.cancel()
            raise FeatureError("feature_timeout", f"no answer in {self.feature_timeout * 1e3:.0f} ms") from None

    def pair_features(self, uf: dict, items: np.ndarray, extra: dict) -> pd.DataFrame:
        """Run the exact training-time transform on a one-user view of the online features."""
        it = self.items
        view = SimpleNamespace(
            V=it.V, G=it.G, log_pop=it.log_pop, log_pop_recent=it.log_pop_recent, item_mean=it.item_mean,
            item_first_ts=it.item_first_ts, year=it.year,
            recent=np.asarray([uf["recent_items"]], dtype=np.int64),
            u_genre=np.asarray([uf["u_genre"]], dtype=np.float32),
            u_cnt=_arr([uf["u_cnt"]], np.float32), u_mean=_arr([uf["u_mean"]], np.float64),
            u_last_ts=_arr([uf["u_last_ts"]], np.float64), u_year=_arr([uf["u_year"]], np.float64),
            u_logpop=_arr([uf["u_logpop"]], np.float64),
            u_gender=np.asarray([uf["u_gender"]], dtype=np.int64), u_age=np.asarray([uf["u_age"]], dtype=np.int64),
        )
        return FeatureStore.transform(view, np.zeros(len(items), dtype=np.int64), items, extra)

    # ------------------------------------------------------------------ per request
    def _top(self, s: np.ndarray, k: int) -> np.ndarray:
        k = min(k, int(np.isfinite(s).sum()))
        top = np.argpartition(-s, k - 1)[:k] if k < len(s) else np.arange(len(s))
        return top[np.argsort(-s[top], kind="stable")]

    @torch.no_grad()
    def _candidates_and_features(self, user_id: int, uf: dict, timings: dict | None = None):
        timings = {} if timings is None else timings
        t = time.perf_counter()
        seen = np.asarray(uf["history_items"], dtype=np.int64)
        hist = np.full(self.cfg.hist_len, self.model.pad, dtype=np.int64)
        last = seen[-self.cfg.hist_len:]
        hist[:len(last)] = last
        q = self.model.user_vec(torch.tensor([user_id]), torch.from_numpy(hist)[None]).numpy()[0]
        t = _lap(timings, "user_tower", t)

        k = self.k
        s_tt = self.items.V @ q
        s_tt[seen] = -np.inf
        tt_top = self._top(s_tt, k)
        r_tt = np.full(self.n_items, k, np.float32)
        r_tt[tt_top] = np.arange(len(tt_top))
        s_e = self.B[seen].sum(0)
        s_e[seen] = -np.inf
        r_e = np.full(self.n_items, k, np.float32)
        if self.multi:
            e_top = self._top(s_e, k)
            r_e[e_top] = np.arange(len(e_top))
            cands = np.union1d(tt_top, e_top)
        else:
            cands = np.sort(tt_top)
        t = _lap(timings, "retrieval", t)

        feats = self.pair_features(uf, cands, {"tt_score": s_tt[cands], "tt_rank": r_tt[cands],
                                               "ease_score": s_e[cands], "ease_rank": r_e[cands]})
        _lap(timings, "transform", t)
        return cands, feats

    def _fallback(self, user_id: int, n: int, source: str, reason: str | None, timings: dict,
                  t0: float) -> Recommendation:
        timings["total"] = (time.perf_counter() - t0) * 1e3
        return Recommendation(user_id, self.popular[:n], np.zeros(min(n, len(self.popular))), source,
                              timings_ms=timings, reason=reason)

    def recommend(self, user_id: int, n: int = 10) -> Recommendation:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        if not 0 <= user_id < self.n_users:  # the user tower has no embedding for this id
            return self._fallback(user_id, n, "popular", None, timings, t0)
        try:
            uf = self._features_with_deadline(user_id)
        except FeatureError as e:
            _lap(timings, "features", t0)
            log.warning("fallback user=%s %s", user_id, e)
            return self._fallback(user_id, n, "fallback", e.reason, timings, t0)
        t = _lap(timings, "features", t0)
        if uf is None:
            return self._fallback(user_id, n, "popular", None, timings, t0)
        try:
            cands, feats = self._candidates_and_features(user_id, uf, timings)
            t = time.perf_counter()
            scores = self.booster.predict(feats[self.feature_names].to_numpy(np.float64), num_threads=1)
            order = np.argsort(-scores, kind="stable")[:n]
            _lap(timings, "ranker", t)
        except Exception:
            log.exception("ranking failed for user=%s", user_id)
            return self._fallback(user_id, n, "fallback", "ranking_error", timings, t0)
        timings["total"] = (time.perf_counter() - t0) * 1e3
        return Recommendation(user_id, cands[order], scores[order], "two-stage", len(cands), timings)


def _lap(timings: dict, stage: str, since: float) -> float:
    now = time.perf_counter()
    timings[stage] = (now - since) * 1e3
    return now
