"""Feast definitions: one entity per side, one feature view per side.

* ``user_features`` is read from the online store on every request (one row).
* ``item_features`` is read once at startup and cached in memory: the catalog is small
  (3.7k items) and changes only when the batch job runs, so a per-request lookup of
  ~300 candidate rows would cost latency for no freshness gain.

The offline sources are Parquet files written by ``serving/build_artifacts.py``. Every
value here is computed by the same batch code the ranker was trained with
(``recsys.features.FeatureStore``), so training and serving cannot drift apart.

Every row also carries ``build_id``, the id of the batch job that wrote it. The model files
carry the same id in ``meta.json``, and the service refuses rows from any other build, so a
feature store refreshed by a different build cannot silently pair new features with an old
model.
"""
from __future__ import annotations

from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Array, Float32, Float64, Int64, String

N_RECENT = 5


def definitions() -> list:
    """Source paths are relative to the feature repo, so the repo can be copied anywhere."""
    user = Entity(name="user", join_keys=["user_id"], value_type=ValueType.INT64)
    item = Entity(name="item", join_keys=["item_id"], value_type=ValueType.INT64)

    user_src = FileSource(name="user_source", path="data/user_features.parquet",
                          timestamp_field="event_timestamp")
    item_src = FileSource(name="item_source", path="data/item_features.parquet",
                          timestamp_field="event_timestamp")

    user_view = FeatureView(
        name="user_features",
        entities=[user],
        ttl=timedelta(days=365 * 30),  # MovieLens timestamps are from 2000-2003
        schema=[
            Field(name="u_cnt", dtype=Float32),
            Field(name="u_mean", dtype=Float64),
            Field(name="u_last_ts", dtype=Float64),
            Field(name="u_year", dtype=Float64),
            Field(name="u_logpop", dtype=Float64),
            Field(name="u_gender", dtype=Int64),
            Field(name="u_age", dtype=Int64),
            Field(name="u_genre", dtype=Array(Float32)),
            Field(name="recent_items", dtype=Array(Int64)),   # last N_RECENT items, oldest first, -1 = none
            Field(name="history_items", dtype=Array(Int64)),  # every seen item, oldest first
            Field(name="build_id", dtype=String),
        ],
        source=user_src,
        online=True,
    )
    item_view = FeatureView(
        name="item_features",
        entities=[item],
        ttl=timedelta(days=365 * 30),
        schema=[
            Field(name="i_log_pop", dtype=Float32),
            Field(name="i_log_pop_recent", dtype=Float64),
            Field(name="i_mean", dtype=Float64),
            Field(name="i_first_ts", dtype=Float64),
            Field(name="i_year", dtype=Float64),
            Field(name="i_vec", dtype=Array(Float32)),       # two-tower item embedding
            Field(name="i_genres", dtype=Array(Float32)),
            Field(name="build_id", dtype=String),
        ],
        source=item_src,
        online=True,
    )
    return [user, item, user_view, item_view]


USER_FEATURES = [f"user_features:{n}" for n in (
    "u_cnt", "u_mean", "u_last_ts", "u_year", "u_logpop", "u_gender", "u_age",
    "u_genre", "recent_items", "history_items", "build_id")]
ITEM_FEATURES = [f"item_features:{n}" for n in (
    "i_log_pop", "i_log_pop_recent", "i_mean", "i_first_ts", "i_year", "i_vec", "i_genres", "build_id")]
