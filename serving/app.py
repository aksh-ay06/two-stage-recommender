"""HTTP API.

    uvicorn serving.app:app --port 8000
    GET /recommend/{user_id}?n=10   ranked items with titles and per-stage timings
    GET /healthz                     liveness: the process is up and the model is loaded
    GET /readyz                      readiness: the online store answers, in time, with this build's rows
    GET /metrics                     Prometheus metrics

ARTIFACTS_DIR (default ./artifacts) and FEAST_YAML (default feature_store.yaml) pick the
model and the online store. FEATURE_TIMEOUT_MS (default 100) is the deadline for the
feature read; past it the request is served from the popularity fallback.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel

from .recommender import Recommender

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")

STAGES = ("features", "user_tower", "retrieval", "transform", "ranker", "total")
LATENCY = Histogram("recommend_stage_seconds", "Latency of each stage of /recommend", ["stage"],
                    buckets=(.0005, .001, .002, .005, .01, .02, .05, .1, .25, .5, 1))
REQUESTS = Counter("recommend_requests_total", "Recommendations served", ["source"])
FALLBACKS = Counter("recommend_fallbacks_total",
                    "Requests served from the popularity fallback because the personalised path failed",
                    ["reason"])
RESPONSES = Counter("http_responses_total", "HTTP responses by route and status class", ["route", "status"])


class Item(BaseModel):
    item_id: int
    title: str
    score: float


class RecommendResponse(BaseModel):
    user_id: int
    source: str
    fallback_reason: str | None = None
    candidates: int
    items: list[Item]
    timings_ms: dict[str, float]


state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["rec"] = Recommender(Path(os.environ.get("ARTIFACTS_DIR", "artifacts")))
    yield
    state.clear()


app = FastAPI(title="Two-stage recommender", version="1.1", lifespan=lifespan)


@app.middleware("http")
async def count_responses(request: Request, call_next):
    route = request.url.path.split("/")[1] or "root"
    try:
        response = await call_next(request)
    except Exception:
        RESPONSES.labels(route, "5xx").inc()
        raise
    RESPONSES.labels(route, f"{response.status_code // 100}xx").inc()
    return response


def _rec() -> Recommender:
    rec: Recommender | None = state.get("rec")
    if rec is None:
        raise HTTPException(503, "model not loaded")
    return rec


@app.get("/healthz")
def healthz() -> dict:
    """Liveness only. It deliberately does not touch the feature store: restarting an instance
    does not fix a store outage, and requests are still served from the fallback meanwhile."""
    rec = _rec()
    return {"status": "ok", "run": rec.meta["run"], "build_id": rec.build_id, "snapshot": rec.meta["snapshot"],
            "users": rec.n_users, "items": rec.n_items, "multi_source": rec.multi}


@app.get("/readyz")
def readyz() -> dict:
    ok, detail = _rec().ready()
    if not ok:
        raise HTTPException(503, detail)
    return {"status": "ready"}


# A plain `def` endpoint runs in FastAPI's thread pool, so CPU-bound scoring doesn't block the event loop.
@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(user_id: int, n: int = Query(10, ge=1, le=100)) -> RecommendResponse:
    rec = _rec()
    r = rec.recommend(user_id, n)
    REQUESTS.labels(r.source).inc()
    if r.reason:
        FALLBACKS.labels(r.reason).inc()
    for stage in STAGES:
        if stage in r.timings_ms:
            LATENCY.labels(stage).observe(r.timings_ms[stage] / 1e3)
    return RecommendResponse(
        user_id=user_id, source=r.source, fallback_reason=r.reason, candidates=r.n_candidates,
        items=[Item(item_id=int(i), title=str(rec.titles[i]), score=float(s))
               for i, s in zip(r.items, r.scores, strict=True)],
        timings_ms={k: round(v, 3) for k, v in r.timings_ms.items()})


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
