"""HTTP API.

    uvicorn serving.app:app --port 8000
    GET /recommend/{user_id}?n=10   ranked items with titles and per-stage timings
    GET /healthz                     liveness + which model is loaded
    GET /metrics                     Prometheus metrics

ARTIFACTS_DIR (default ./artifacts) and FEAST_YAML (default feature_store.yaml) pick the
model and the online store.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel

from .recommender import Recommender

STAGES = ("features", "user_tower", "retrieval", "transform", "ranker", "total")
LATENCY = Histogram("recommend_stage_seconds", "Latency of each stage of /recommend", ["stage"],
                    buckets=(.0005, .001, .002, .005, .01, .02, .05, .1, .25, .5, 1))
REQUESTS = Counter("recommend_requests_total", "Recommendations served", ["source"])


class Item(BaseModel):
    item_id: int
    title: str
    score: float


class RecommendResponse(BaseModel):
    user_id: int
    source: str
    candidates: int
    items: list[Item]
    timings_ms: dict[str, float]


state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["rec"] = Recommender(Path(os.environ.get("ARTIFACTS_DIR", "artifacts")))
    yield
    state.clear()


app = FastAPI(title="Two-stage recommender", version="1.0", lifespan=lifespan)


@app.get("/healthz")
def healthz() -> dict:
    rec: Recommender | None = state.get("rec")
    if rec is None:
        raise HTTPException(503, "model not loaded")
    return {"status": "ok", "run": rec.meta["run"], "snapshot": rec.meta["snapshot"],
            "users": rec.n_users, "items": rec.n_items, "multi_source": rec.multi}


# A plain `def` endpoint runs in FastAPI's thread pool, so CPU-bound scoring doesn't block the event loop.
@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(user_id: int, n: int = Query(10, ge=1, le=100)) -> RecommendResponse:
    rec: Recommender = state["rec"]
    r = rec.recommend(user_id, n)
    REQUESTS.labels(r.source).inc()
    for stage in STAGES:
        if stage in r.timings_ms:
            LATENCY.labels(stage).observe(r.timings_ms[stage] / 1e3)
    return RecommendResponse(
        user_id=user_id, source=r.source, candidates=r.n_candidates,
        items=[Item(item_id=int(i), title=str(rec.titles[i]), score=float(s))
               for i, s in zip(r.items, r.scores, strict=True)],
        timings_ms={k: round(v, 3) for k, v in r.timings_ms.items()})


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
