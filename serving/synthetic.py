"""Small synthetic MovieLens-shaped data and a tiny ranker, so tests and CI need no download."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from recsys.data import GENRES, Dataset
from recsys.features import FeatureStore


def make_dataset(n_users: int = 60, n_items: int = 120, per_user: int = 25, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        items = rng.choice(n_items, size=min(per_user, n_items), replace=False)
        ts = np.sort(rng.choice(np.arange(9.5e8, 9.6e8, dtype=np.int64), size=len(items), replace=False))
        rows += [(u, int(i), int(rng.integers(1, 6)), int(t)) for i, t in zip(items, ts, strict=True)]
    inter = (pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
             .sort_values(["user", "ts", "item"]).reset_index(drop=True))
    users = pd.DataFrame({"gender": rng.integers(0, 2, n_users), "age": rng.integers(0, 7, n_users),
                          "occupation": rng.integers(0, 21, n_users)})
    items = pd.DataFrame({"year": rng.integers(1950, 2000, n_items).astype(float)})
    for g in GENRES:
        items[f"g_{g}"] = rng.integers(0, 2, n_items)
    return Dataset(inter, users, items, n_users, n_items)


def train_tiny_ranker(ds: Dataset, hist_df: pd.DataFrame, V: np.ndarray, seed: int = 0) -> lgb.Booster:
    """A ranker with the production feature set, fit on random labels: only the plumbing matters."""
    rng = np.random.default_rng(seed)
    fs = FeatureStore(ds, hist_df, V)
    users = np.repeat(np.arange(ds.n_users), 20)
    items = rng.integers(0, ds.n_items, len(users))
    extra = {k: rng.random(len(users)).astype(np.float32) for k in ("tt_score", "tt_rank", "ease_score", "ease_rank")}
    df = fs.transform(users, items, extra)
    X = df.drop(columns=["user", "item"])
    y = rng.integers(0, 2, len(df))
    model = lgb.LGBMRanker(n_estimators=5, num_leaves=4, min_child_samples=2, verbose=-1, random_state=seed)
    model.fit(X, y, group=np.full(ds.n_users, 20))
    return model.booster_
