"""Score the *served* path on the offline test set and compare with the offline pipeline's number.

    python -m serving.evaluate_served

Every test user goes through Recommender.recommend (Feast online store, user tower, both
retrievers, the training-time transform, LightGBM), exactly as an HTTP request would. If
serving and the offline pipeline agree, NDCG@10 matches results/runs/<run>/results.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from recsys.data import load_ml1m, make_splits
from recsys.metrics import evaluate

from .recommender import Recommender

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    rec = Recommender(ROOT / "artifacts")
    meta = json.load(open(ROOT / "results" / "runs" / rec.meta["run"] / "results.json"))
    ds = load_ml1m(ROOT / "data")
    sp = make_splits(ds, meta["protocol"], min_rating=meta["min_rating"])
    users = np.sort(sp.test.user.unique())
    targets = sp.test.groupby("user").item.apply(set).reindex(users).tolist()

    ranked, totals = [], []
    for u in users:
        r = rec.recommend(int(u), n=20)
        ranked.append(r.items)
        totals.append(r.timings_ms["total"])
    served = {m: float(v.mean()) for m, v in evaluate(np.vstack(ranked), targets, (10, 20)).items()}
    offline = meta["test"][meta["selected_ranker"]]
    report = {
        "run": rec.meta["run"], "ranker": meta["selected_ranker"], "users": len(users),
        "served": served, "offline": {m: offline[m] for m in served},
        "in_process_latency_ms": {f"p{p}": float(np.percentile(totals, p)) for p in (50, 95, 99)},
    }
    (ROOT / "results" / "served_eval.json").write_text(json.dumps(report, indent=2))
    for m in served:
        print(f"{m:10s} served={served[m]:.4f}  offline={offline[m]:.4f}  diff={served[m] - offline[m]:+.4f}")
    print("in-process latency ms:", {k: round(v, 1) for k, v in report["in_process_latency_ms"].items()})


if __name__ == "__main__":
    main()
