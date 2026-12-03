# API image. Artifacts are built offline (`make artifacts`) and copied in, so the image
# needs no dataset and no training code path at runtime.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serving.txt .
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-serving.txt

COPY recsys/ recsys/
COPY serving/ serving/
ARG ARTIFACTS=artifacts
COPY ${ARTIFACTS}/ artifacts/

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

ENV ARTIFACTS_DIR=/app/artifacts PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s CMD curl -fsS http://localhost:${PORT}/healthz || exit 1
CMD ["sh", "-c", "exec uvicorn serving.app:app --host 0.0.0.0 --port ${PORT} --workers ${WORKERS:-2}"]
