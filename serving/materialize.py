"""Load the Parquet feature snapshot into whichever online store FEAST_YAML points at.

    FEAST_YAML=feature_store.redis.yaml REDIS_URL=localhost:6379 python -m serving.materialize
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from feast import FeatureStore

from .build_artifacts import materialize
from .features_repo import definitions


def main() -> None:
    artifacts = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
    repo = artifacts / "feature_repo"
    yaml = os.environ.get("FEAST_YAML")
    store = FeatureStore(repo_path=str(repo), fs_yaml_file=repo / yaml if yaml else None)
    store.apply(definitions())
    snapshot = datetime.fromisoformat(json.loads((artifacts / "meta.json").read_text())["snapshot"])
    materialize(store, snapshot)
    print(f"materialized snapshot {snapshot.isoformat()} into {store.config.online_store.type}")


if __name__ == "__main__":
    main()
