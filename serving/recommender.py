"""The online path: one request = one user, from Feast features to a ranked list.

    user features (Feast online store) -> user tower -> two-tower top-k  UNION  EASE top-k
    -> pair features (the training-time FeatureStore.transform) -> LightGBM LambdaRank -> top-n

Item-side data (embeddings, statistics, EASE weights) is loaded once at startup.
"""
from __future__ import annotations

import json
import os
import threading
import time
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


def _arr(values, dtype) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=dtype)


@dataclass
class Recommendation:
    user_id: int
    items: np.ndarray
    scores: np.ndarray
    source: str                       # "two-stage" or "popular" (cold start)
    n_candidates: int = 0
    timings_ms: dict = field(default_factory=dict)


class Recommender:
    def __init__(self, artifacts: Path, feast_yaml: str | None = None, threads: int = 1):
        torch.set_num_threads(threads)
        self.dir = Path(artifacts)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self._feast_yaml = feast_yaml or os.environ.get("FEAST_YAML")
        self._local = threading.local()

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

    # ------------------------------------------------------------------ startup
    @property
    def store(self):
        """One Feast client per thread: the SQLite online store keeps a connection that must not be
        shared across threads, and FastAPI runs sync endpoints on a thread pool."""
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
        self.items = SimpleNamespace(
            log_pop=_arr(f["i_log_pop"], np.float32),
            log_pop_recent=_arr(f["i_log_pop_recent"], np.float64),
            item_mean=_arr(f["i_mean"], np.float64),
            item_first_ts=_arr(f["i_first_ts"], np.float64),
            year=_arr(f["i_year"], np.float64),
            V=np.asarray(f["i_vec"], dtype=np.float32),
            G=np.asarray(f["i_genres"], dtype=np.float32),
        )
        assert self.items.V.shape == (self.n_items, self.cfg.dim)
        assert self.items.G.shape == (self.n_items, len(GENRES))

    # ------------------------------------------------------------------ per request
    def user_features(self, user_id: int) -> dict | None:
        if not 0 <= user_id < self.n_users:
            return None
        f = self.store.get_online_features(features=USER_FEATURES, entity_rows=[{"user_id": user_id}]).to_dict()
        if f["history_items"][0] is None:
            return None
        return {k: v[0] for k, v in f.items()}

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

    def _top(self, s: np.ndarray, k: int) -> np.ndarray:
        k = min(k, int(np.isfinite(s).sum()))
        top = np.argpartition(-s, k - 1)[:k] if k < len(s) else np.arange(len(s))
        return top[np.argsort(-s[top], kind="stable")]

    @torch.no_grad()
    def recommend(self, user_id: int, n: int = 10) -> Recommendation:
        t0 = time.perf_counter()
        uf = self.user_features(user_id)
        t1 = time.perf_counter()
        if uf is None:
            return Recommendation(user_id, self.popular[:n], np.zeros(min(n, len(self.popular))), "popular",
                                  timings_ms={"features": (t1 - t0) * 1e3, "total": (t1 - t0) * 1e3})

        seen = np.asarray(uf["history_items"], dtype=np.int64)
        hist = np.full(self.cfg.hist_len, self.model.pad, dtype=np.int64)
        last = seen[-self.cfg.hist_len:]
        hist[:len(last)] = last
        q = self.model.user_vec(torch.tensor([user_id]), torch.from_numpy(hist)[None]).numpy()[0]
        t2 = time.perf_counter()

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
        t3 = time.perf_counter()

        feats = self.pair_features(uf, cands, {"tt_score": s_tt[cands], "tt_rank": r_tt[cands],
                                               "ease_score": s_e[cands], "ease_rank": r_e[cands]})
        t4 = time.perf_counter()
        scores = self.booster.predict(feats[self.feature_names].to_numpy(np.float64), num_threads=1)
        order = np.argsort(-scores, kind="stable")[:n]
        t5 = time.perf_counter()
        ms = lambda a, b: (b - a) * 1e3  # noqa: E731
        return Recommendation(
            user_id, cands[order], scores[order], "two-stage", len(cands),
            {"features": ms(t0, t1), "user_tower": ms(t1, t2), "retrieval": ms(t2, t3),
             "transform": ms(t3, t4), "ranker": ms(t4, t5), "total": ms(t0, t5)})
