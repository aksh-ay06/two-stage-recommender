"""Offline batch job: everything the online service needs, written to one directory.

    python -m serving.build_artifacts --run last_k_minr1_seed44          # the real model
    python -m serving.build_artifacts --synthetic --out artifacts-test   # tiny, for CI and tests

Outputs in ``--out``:
    model.pt, model_config.json   two-tower weights (the user tower runs per request)
    ease_B.npy                    EASE item-item weights (float32)
    ranker.txt                    LightGBM LambdaRank model from the selected offline run
    items.parquet, users.parquet  display data and id maps
    meta.json                     run name, build id, candidate settings, snapshot time
    feature_repo/                 Feast repo: feature_store.yaml, Parquet sources, registry
                                  and a materialized SQLite online store

The served model is the one evaluated offline: two-tower, EASE and features fit on the
TEST-stage history (``train_val``), with the ranker chosen on validation. Retraining on
the full log for production is the same job with a different history frame.

The build is atomic: everything is written to a sibling temp directory, ``meta.json`` last,
and only then swapped into ``--out``. A crashed build leaves the previous artifacts intact.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import uuid
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from recsys.baselines import binary_matrix, ease_weights
from recsys.data import Dataset, load_ml1m, make_splits
from recsys.features import FeatureStore
from recsys.two_tower import HistoryIndex, TwoTower, TwoTowerConfig, embed_all

from .features_repo import N_RECENT, definitions

ROOT = Path(__file__).resolve().parents[1]

FEATURE_STORE_YAML = """\
project: two_stage_recommender
provider: local
registry: data/registry.db
online_store:
  type: sqlite
  path: data/online_store.db
offline_store:
  type: file
entity_key_serialization_version: 3
"""

# Same repo, Redis online store (docker compose). REDIS_URL is read from the environment.
FEATURE_STORE_REDIS_YAML = """\
project: two_stage_recommender
provider: local
registry: data/registry.db
online_store:
  type: redis
  connection_string: ${REDIS_URL}
offline_store:
  type: file
entity_key_serialization_version: 3
"""


def load_booster(path: Path) -> lgb.Booster:
    # Booster(model_file=...) fails on some Windows paths; the model text itself is fine.
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


def feature_frames(ds: Dataset, hist_df: pd.DataFrame, V: np.ndarray, snapshot: datetime, build_id: str):
    """Per-user and per-item rows for Feast, taken straight from the training-time FeatureStore."""
    fs = FeatureStore(ds, hist_df, V, n_recent=N_RECENT)
    history = hist_df.groupby("user").item.apply(lambda s: s.to_numpy(np.int64).tolist())
    users = np.arange(ds.n_users)
    user_df = pd.DataFrame({
        "user_id": users,
        "u_cnt": fs.u_cnt.astype(np.float32),
        "u_mean": fs.u_mean.astype(np.float64),
        "u_last_ts": fs.u_last_ts.astype(np.float64),
        "u_year": fs.u_year.astype(np.float64),
        "u_logpop": fs.u_logpop.astype(np.float64),
        "u_gender": fs.u_gender.astype(np.int64),
        "u_age": fs.u_age.astype(np.int64),
        "u_genre": list(fs.u_genre.astype(np.float32)),
        "recent_items": list(fs.recent.astype(np.int64)),
        "history_items": [history.get(u, []) for u in users],
    })
    items = np.arange(ds.n_items)
    item_df = pd.DataFrame({
        "item_id": items,
        "i_log_pop": fs.log_pop.astype(np.float32),
        "i_log_pop_recent": fs.log_pop_recent.astype(np.float64),
        "i_mean": fs.item_mean.astype(np.float64),
        "i_first_ts": fs.item_first_ts.astype(np.float64),
        "i_year": fs.year.astype(np.float64),
        "i_vec": list(V.astype(np.float32)),
        "i_genres": list(fs.G.astype(np.float32)),
    })
    for df in (user_df, item_df):
        df["event_timestamp"] = snapshot
        df["build_id"] = build_id
    return user_df, item_df


def write_feature_repo(repo: Path, user_df: pd.DataFrame, item_df: pd.DataFrame, snapshot: datetime) -> None:
    from feast import FeatureStore as FeastStore

    if repo.exists():
        shutil.rmtree(repo)
    (repo / "data").mkdir(parents=True)
    (repo / "feature_store.yaml").write_text(FEATURE_STORE_YAML)
    (repo / "feature_store.redis.yaml").write_text(FEATURE_STORE_REDIS_YAML)
    user_df.to_parquet(repo / "data" / "user_features.parquet", index=False)
    item_df.to_parquet(repo / "data" / "item_features.parquet", index=False)

    store = FeastStore(repo_path=str(repo))
    store.apply(definitions())
    materialize(store, snapshot)
    close_online_store(store)


def close_online_store(store) -> None:
    """Release the SQLite file so the build directory can be renamed (Windows locks open files)."""
    conn = getattr(store._get_provider().online_store, "_conn", None)
    if conn is not None:
        conn.close()
        store._get_provider().online_store._conn = None


def materialize(store, snapshot: datetime) -> None:
    store.materialize(start_date=snapshot - timedelta(days=1), end_date=snapshot + timedelta(days=1))


def build(ds: Dataset, hist_df: pd.DataFrame, model: TwoTower, cfg: TwoTowerConfig, booster: lgb.Booster,
          ease_lambda: float, multi_source: bool, candidates: int, out: Path, run: str,
          titles: pd.Series | None = None) -> dict:
    """Write a complete artifact set to a temp directory, then swap it into ``out``."""
    out = Path(out)
    tmp = out.with_name(f"{out.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        meta = _write(ds, hist_df, model, cfg, booster, ease_lambda, multi_source, candidates, tmp, run, titles)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _swap(tmp, out)
    return meta


def _swap(new: Path, out: Path) -> None:
    """Replace ``out`` with ``new``. Directory renames are atomic on one filesystem; the only
    window without a complete ``out`` is between the two renames, and ``out.old-*`` still
    holds the previous build if the process dies there."""
    old = out.with_name(f"{out.name}.old-{uuid.uuid4().hex[:8]}")
    if out.exists():
        out.rename(old)
    new.rename(out)
    shutil.rmtree(old, ignore_errors=True)


def _write(ds, hist_df, model, cfg, booster, ease_lambda, multi_source, candidates, out: Path, run, titles) -> dict:
    t0 = time.time()
    out.mkdir(parents=True)
    model.eval()
    hidx = HistoryIndex(hist_df, model.pad, cfg.hist_len)
    _, V = embed_all(model, hidx, ds.n_users, ds.n_items)
    B = ease_weights(binary_matrix(hist_df, ds.n_users, ds.n_items), ease_lambda).astype(np.float32)

    torch.save(model.state_dict(), out / "model.pt")
    (out / "model_config.json").write_text(json.dumps(asdict(cfg), indent=2))
    np.save(out / "ease_B.npy", B)
    booster.save_model(str(out / "ranker.txt"))

    items = pd.DataFrame({"item_id": np.arange(ds.n_items)})
    items["title"] = titles.reindex(items.item_id).fillna("").to_numpy() if titles is not None else ""
    items.to_parquet(out / "items.parquet", index=False)
    ds.users.reset_index(names="user_id").to_parquet(out / "users.parquet", index=False)
    ds.items.reset_index(names="item_id").to_parquet(out / "item_attrs.parquet", index=False)

    snapshot = datetime.fromtimestamp(int(hist_df.ts.max()), tz=UTC)
    build_id = f"{run}-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    user_df, item_df = feature_frames(ds, hist_df, V, snapshot, build_id)
    write_feature_repo(out / "feature_repo", user_df, item_df, snapshot)

    pop = np.bincount(hist_df.item.to_numpy(), minlength=ds.n_items)
    meta = {
        "run": run, "build_id": build_id, "multi_source": multi_source, "candidates_per_source": candidates,
        "n_users": ds.n_users, "n_items": ds.n_items, "snapshot": snapshot.isoformat(),
        "popular_items": np.argsort(-pop)[:500].tolist(),  # cold-start fallback
        "build_sec": round(time.time() - t0, 1),
    }
    # Written last: a directory without meta.json is not a complete build.
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def build_real(run: str, out: Path) -> dict:
    meta = json.load(open(ROOT / "results" / "runs" / run / "results.json"))
    ds = load_ml1m(ROOT / "data")
    sp = make_splits(ds, meta["protocol"], min_rating=meta["min_rating"])
    cfg = TwoTowerConfig(**meta["two_tower_config"])
    weights = ROOT / "cache" / f"{run}_e{cfg.epochs}.tt_test.pt"
    if not weights.exists():
        raise SystemExit(f"missing {weights}: run `python run_pipeline.py --seed {meta['seed']}` first")
    model = TwoTower(ds, cfg)
    model.load_state_dict(torch.load(weights))
    booster = load_booster(ROOT / "results" / "runs" / run / "ranker.txt")
    return build(ds, sp.train_val, model, cfg, booster, meta["baseline_params"]["EASE"],
                 meta["selected_pool"] == "all", 200, out, run, titles=ds.items.title)


def build_synthetic(out: Path, n_users: int = 60, n_items: int = 120, seed: int = 0) -> dict:
    """A tiny model with the real artifact layout, for tests and the CI container smoke test."""
    from .synthetic import make_dataset, train_tiny_ranker

    ds = make_dataset(n_users, n_items, seed=seed)
    cfg = TwoTowerConfig(dim=16, hist_len=10, epochs=1, seed=seed)
    torch.manual_seed(seed)
    model = TwoTower(ds, cfg)
    hidx = HistoryIndex(ds.interactions, model.pad, cfg.hist_len)
    _, V = embed_all(model, hidx, ds.n_users, ds.n_items)
    booster = train_tiny_ranker(ds, ds.interactions, V, seed=seed)
    return build(ds, ds.interactions, model, cfg, booster, 50.0, True, 20, out, "synthetic",
                 titles=pd.Series([f"Item {i}" for i in range(ds.n_items)]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="last_k_minr1_seed44")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    meta = build_synthetic(args.out) if args.synthetic else build_real(args.run, args.out)
    print(json.dumps({k: v for k, v in meta.items() if k != "popular_items"}, indent=2))


if __name__ == "__main__":
    main()
