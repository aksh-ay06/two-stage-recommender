"""Beyond-accuracy metrics for one MovieLens run: coverage, popularity bias, novelty, diversity.

    python scripts/beyond_accuracy.py --run results/runs/last_k_minr1_seed44

Reads the run's per_user.pkl (top-50 test lists per system) and results.json, rebuilds the
same split to get train+val popularity, and writes beyond_accuracy.csv into the run folder.

Metrics at K (default 10), over all test users:
  coverage@K      share of the catalog recommended to at least one user
  gini@K          Gini of exposure counts over the whole catalog (0 = even, 1 = one item)
  head_share@K    share of recommendations from the 10% most popular items
  mean_pop_pct@K  mean popularity percentile of recommended items (100 = most popular)
  novelty@K       mean self-information, -log2(share of users who interacted with the item)
  ild_genre@K     intra-list diversity: mean pairwise Jaccard distance of genre sets
The same numbers for the users' actual held-out items are reported as "Held-out items".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recsys.data import load_ml1m, make_splits  # noqa: E402

SYSTEMS = ["Popularity", "Item-kNN", "EASE", "Two-tower", "GBM on two-tower candidates"]


def gini(counts: np.ndarray) -> float:
    x = np.sort(counts.astype(float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def ild(lists: list[np.ndarray], G: np.ndarray) -> float:
    vals = []
    for items in lists:
        g = G[items]
        inter = g @ g.T
        size = g.sum(1)
        union = size[:, None] + size[None, :] - inter
        jd = 1 - inter / np.maximum(union, 1)
        n = len(items)
        if n > 1:
            vals.append(jd[np.triu_indices(n, 1)].mean())
    return float(np.mean(vals))


def metrics(lists: list[np.ndarray], n_items: int, pop: np.ndarray, n_users: int, G: np.ndarray) -> dict:
    flat = np.concatenate(lists)
    exposure = np.bincount(flat, minlength=n_items)
    pct = pd.Series(pop).rank(pct=True).to_numpy() * 100
    head = pop >= np.quantile(pop, 0.9)
    p = np.maximum(pop, 1) / n_users
    return {
        "coverage": (exposure > 0).mean(),
        "gini": gini(exposure),
        "head_share": head[flat].mean(),
        "mean_pop_pct": pct[flat].mean(),
        "novelty": (-np.log2(p[flat])).mean(),
        "ild_genre": ild(lists, G),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    meta = json.load(open(args.run / "results.json"))
    per_user = pd.read_pickle(args.run / "per_user.pkl")

    ds = load_ml1m(ROOT / "data")
    sp = make_splits(ds, meta["protocol"], min_rating=meta["min_rating"])
    pop = np.bincount(sp.train_val.item.to_numpy(), minlength=ds.n_items)
    n_hist_users = sp.train_val.user.nunique()
    G = ds.genre_matrix

    selected = meta["selected_ranker"]
    systems = {s: s for s in SYSTEMS} | {"Two-stage (selected)": selected}
    rows = {}
    for label, key in systems.items():
        lists = list(per_user["ranked"][key][:, : args.k])
        rows[label] = metrics(lists, ds.n_items, pop, n_hist_users, G)
    held = [np.fromiter(t, dtype=int) for t in per_user["targets"]]
    rows["Held-out items"] = metrics(held, ds.n_items, pop, n_hist_users, G)

    table = pd.DataFrame(rows).T
    table.columns = [f"{c}@{args.k}" for c in table.columns]
    table.to_csv(args.run / "beyond_accuracy.csv")
    print(f"{meta['run']}: {len(per_user['users']):,} test users, {ds.n_items:,} items, selected = {selected}")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
