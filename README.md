# Two-Stage Recommender: Two-Tower + EASE Retrieval, GBM Reranking

[![CI](https://github.com/aksh-ay06/two-stage-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/aksh-ay06/two-stage-recommender/actions/workflows/ci.yml)

An end-to-end recommender on **MovieLens-1M** (1M ratings, 6,040 users, 3,706 movies),
repeated on **H&M** (31.8M purchases, 1.37M customers, 105k articles; see
[below](#hm-105k-articles-real-purchases)):

1. **Retrieval:** a PyTorch two-tower model and a closed-form EASE model each pick their top
   200 items per user from the full catalog. Their union, about 310 items, is the candidate set.
2. **Ranking:** a LightGBM LambdaRank model reorders the candidates using 38 user, item and
   user×item features, including both retrievers' scores and ranks.
3. **Offline evaluation:** NDCG@K and Recall@K against tuned **EASE** and **Item-kNN**
   baselines, on 3 protocols, with 3 seeds and paired-bootstrap confidence intervals. Every
   modelling decision is made on validation, never on test, including the choice of
   candidate pool.
4. **Serving (the MovieLens-1M model; H&M is offline only, see [Limits](#limits-and-scaling)):**
   a FastAPI service with a Feast online feature store, containerized, load tested and
   fault-injection tested. Served on all 6,040 test users it reproduces the offline NDCG@10 exactly (0.1608);
   p50 9 ms, p99 18 ms per request over HTTP. FAISS HNSW is benchmarked against brute force up
   to 1M items. See [Serving](#serving).
5. **Online plan:** an A/B test design in [`AB_TEST_PLAN.md`](AB_TEST_PLAN.md).

## Headline results (test set; details in [`RESULTS.md`](RESULTS.md))

NDCG@10 by protocol:

| Protocol | Two-tower | EASE (tuned) | Two-tower cands + GBM | **Two-stage (selected)** | vs two-tower | vs EASE |
|---|---|---|---|---|---|---|
| Leave-last-5, 3 seeds | 0.113 | 0.071 | 0.139 | **0.158** | **+36% to +43%** | **+117% to +126%** |
| Ratings ≥ 4 only | 0.086 | 0.072 | 0.114 | **0.130** | **+50%** | **+80%** |
| Global time split | 0.187 | 0.284 | 0.254 | **0.303** | **+62%** | **+6.7% [+2.2, +11.4]** |

"Two-tower cands + GBM" is the earlier single-source version of the system. Adding EASE as
a second source beats it by 12–19% on every run.

![NDCG@K](results/figures/ndcg_at_k.png)

**What the experiments show:**

- **Two retrievers beat either one.** The two-tower model and EASE overlap less than their
  similar recall suggests. Their union holds 74.5% of the held-out items under
  leave-last-5, against 62.7% for the two-tower model alone. On the global time split it
  holds 48.7%, against 31.7%.
- **The multi-source system now beats EASE on the strict global time split.** The
  single-source version lost to it by 10.7%. There, EASE features on two-tower candidates
  aren't enough; the extra candidates are what make the difference.
- **Under leave-last-5, EASE helps mostly as a feature.** On the same two-tower
  candidates, adding EASE's score and rank as features gives +12%. Adding EASE's
  candidates gives another +3%.
- **Recency features are still the biggest single contributor.** Removing them costs 17%,
  yet sorting by recency alone is 23% worse than the two-tower order. The GBM's value is
  in weighing recency against long-term co-occurrence (EASE) and the two-tower score.
- **Serving fits a real latency budget:** 8 ms p50 and 17 ms p99 end to end on one CPU
  thread, with the GBM taking about 75% of that. Brute-force retrieval is fine up to about
  50k items. At 1M items, HNSW is 5× faster at 97.6% recall.

## H&M: 105k articles, real purchases

The same two-stage design on the H&M Kaggle data, with weekly stages like the competition:
test is the last week (2020-09-16 to 22), validation the week before, and the rankers also
train on the two weeks before that. Each stage sees a 12-week history window and gets its
own two-tower model, trained on that history only. Candidates are the union of four
sources: two-tower top 100, EASE top 50, the customer's past purchases (re-buy) and last
week's best-sellers, about 163 articles per user. Test results for the 49,219 test-week
buyers with history, one seed:

| System | MAP@12 | Recall@12 | NDCG@12 |
|---|---|---|---|
| Popularity (last week) | 0.0091 | 0.0255 | 0.0161 |
| Re-buy, then popular | 0.0331 | 0.0634 | 0.0462 |
| EASE (tuned) | 0.0148 | 0.0394 | 0.0247 |
| Two-tower | 0.0076 | 0.0229 | 0.0140 |
| GBM on two-tower candidates | 0.0207 | 0.0419 | 0.0310 |
| **Two-stage (multi-source GBM, selected on validation)** | **0.0404** | **0.0817** | **0.0581** |

These scores aren't comparable to the Kaggle leaderboard, which scored a later week and
every buyer, including those with no history.

- **The two-stage system beats re-buy-then-popular, the strongest baseline, by 21.8% on
  MAP@12** [+19.5, +24.3], and EASE by 172%.
- **Ranker training data mattered more than any model change.** Training the rankers on
  three weeks instead of one raised MAP@12 by about 7%. Giving the test stage its own
  two-tower model improved the two-tower but not the final system.
- **Retrieval is the bottleneck.** The four-source union holds only 19.0% of what users
  buy. Each source alone finds 5–9%, and they overlap little.
- **The two-tower model earns its place as a candidate source, not as a feature.** Alone it
  ranks below last-week popularity, but as a source it has the highest recall of the four
  (9.3%). Its scores add nothing to the ranker (−0.5% [−1.7, +0.6] without them).

Full setup, validation numbers and caveats are in [`RESULTS.md` §7](RESULTS.md#7-hm-105k-articles-real-purchases).

## Architecture
```
                         ┌─ user tower · item tower ─ dot product ─ top-200 ─┐
user history + profile ──┤                                                    ├─ union (~310) ─► FeatureStore.transform ─► LightGBM LambdaRank ─► top-K
                         └─ EASE: history · B (item-item) ─────────── top-200 ─┘                 (precomputed offline;
                                                                                                  both sources' score + rank)
```

**Two-tower model** (`recsys/two_tower.py`)
* User tower: user ID, gender, age, occupation, and the mean of the user's last 30 item
  embeddings. During training the history includes only items **before** the target, so
  the target can't leak into its own input.
* Item tower: item ID, genre multi-hot, and release-year bucket.
* Both towers output L2-normalized 64-dimensional vectors.
* Loss: in-batch softmax with temperature 0.05. A logQ correction offsets the popularity
  bias of in-batch negatives, and duplicate positives within a batch are masked.

**Candidate merge** (`recsys/candidates.py`): the union of both sources' top 200. Every
candidate gets `tt_score`, `tt_rank`, `ease_score` and `ease_rank`. A source that didn't
retrieve the item gets rank 200.

**Reranker** (`recsys/features.py`, `recsys/ranker.py`)
* `FeatureStore` precomputes every user and item statistic offline from the history log.
  `transform()` is the cheap online step, and it works in chunks to keep memory bounded.
* Features:
  * both retrievers' score and rank;
  * the candidate's similarity to the user's last 5 items;
  * item popularity (overall and recent), mean rating and age;
  * user activity and mean rating;
  * genre affinity;
  * popularity, year and rating gaps between the item and the user's usual taste.
* Validation users are split into ranker-train users and ranker-holdout users. The holdout
  users drive early stopping and the choice among six ranker variants: the two candidate
  pools, plus feature-group ablations.

**Baselines** (`recsys/baselines.py`): Popularity, Item-kNN (cosine, top-k neighbours) and
EASE (closed form). The tuning grids are wide enough that every chosen value is inside the
grid, not at its edge.

## Serving

```text
                    offline batch job (serving/build_artifacts.py)
   history ──► two-tower item vectors, EASE B, user/item stats ──► Parquet ──► Feast ──► online store
                                                                                          (SQLite in the image,
                                                                                           Redis in docker compose)
   request ──► FastAPI /recommend/{user_id}
                 1. user features         Feast online read (one row)
                 2. user tower            PyTorch, last 30 items
                 3. retrieval             two-tower top-200 ∪ EASE top-200, seen items masked
                 4. pair features         the training-time FeatureStore.transform, unchanged
                 5. rank                  LightGBM LambdaRank → top n
               unknown user ──► popularity fallback (cold start)
               store down / slow / bad row ──► popularity fallback, with a reason
```

**No training/serving skew, by construction and by test.** Feature values are computed once, by
the same `FeatureStore` code the ranker was trained on, and written to Feast. Online, the
service rebuilds a one-user view of those features and calls the same `transform`. A unit test
checks every pair feature is bit-identical to the offline path, and a full replay of the test
set through the service gives exactly the offline metrics:

| Seed 44, 6,040 test users | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 |
|---|---|---|---|---|
| Offline pipeline (`results.json`) | 0.1608 | 0.1838 | 0.2020 | 0.2802 |
| Served path (`serving/evaluate_served.py`) | 0.1608 | 0.1838 | 0.2020 | 0.2802 |

**Load test** (Locust, closed loop, 2% unknown users; `uvicorn --workers 2` and the load
generator on the same 4-core laptop, so these numbers are a floor):

| Concurrency | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) | Failures |
|---:|---:|---:|---:|---:|---:|
| 1 | 95 | 9 | 14 | 18 | 0 |
| 4 | 161 | 23 | 31 | 37 | 0 |
| 16 | 102 | 100 | 130 | 170 | 0 |
| 32 | 146 | 180 | 330 | 470 | 0 |

Two workers saturate at about four requests in flight. Past that, throughput stays flat and
latency grows with queue length, so the Cloud Run config caps concurrency at 4 per instance and
scales out instead. The first load test also found a real bug: Feast's SQLite online store keeps
one connection per client, and FastAPI runs sync endpoints on a thread pool, so concurrent
requests failed with `sqlite3.InterfaceError`. The service now keeps one Feast client per thread,
and `test_concurrent_requests_do_not_share_feast_connections` fails without that fix.

**Failure handling.** A recommendation row should never be what breaks a page, so
`/recommend` always returns a list and says where it came from: `two-stage`, `popular` (cold
start) or `fallback` with a `fallback_reason`. Each fault below is a test in
`tests/test_serving.py`:

| Fault | Behaviour |
|---|---|
| Online store raises (Redis down, dropped table) | fallback, `feature_store_error` |
| Online store slower than `FEATURE_TIMEOUT_MS` (100 ms) | fallback, `feature_timeout`, in about 100 ms |
| No row for a known user (store emptied) | fallback, `missing_features` (not mistaken for a cold start) |
| Row fails validation (item id out of range, NaN or missing values) | fallback, `invalid_features` |
| Row written by a different build | fallback, `stale_features` |
| Ranker raises | fallback, `ranking_error`, logged with the traceback |
| Empty online store, or item features from another build, at startup | refuses to start |
| Ranker expects features the transform doesn't produce | refuses to start (a full request runs before traffic) |

Feature reads run on their own small thread pool with a deadline, so a hung store costs each
request at most 100 ms and ties up at most 8 threads, not the API's. Fallbacks are counted
by reason (`recommend_fallbacks_total`) and responses by status (`http_responses_total`), so a
degraded service shows up on a dashboard instead of looking healthy. `/healthz` is liveness and
never touches the store, since restarting an instance doesn't fix a store outage; `/readyz`
reads a real row through the same deadline and validation, and is what the Cloud Run startup
probe and CI wait on.

**Model and features can't drift apart.** Every artifact build gets a `build_id`, written into
`meta.json` next to the model and into every feature row. The service refuses to start if the
item features come from another build, and falls back per request if a user row does. That
covers the Redis setup, where the model ships in the image but the features are loaded by a
separate `materialize` job. The build itself is atomic: everything is written to a temporary
directory, `meta.json` last, and swapped in only when complete, so a failed build leaves the
previous artifacts untouched.

**What's where**
- `serving/build_artifacts.py`: offline batch job; `--synthetic` builds a tiny model with the
  same layout for tests and CI.
- `serving/features_repo.py`: Feast entities and feature views.
- `serving/recommender.py`, `serving/app.py`: online path and HTTP API (`/recommend`,
  `/healthz`, `/readyz`, Prometheus `/metrics` with per-stage latency, fallbacks by reason
  and responses by status).
- `Dockerfile`, `docker-compose.yml`: API image; compose adds Redis as the online store and a
  one-shot materialize job.
- `.github/workflows/ci.yml`: lint and tests, then builds the image with synthetic artifacts
  and smoke-tests the running container.
- `infra/terraform/`: Cloud Run service, Artifact Registry and runtime service account
  (scale to zero). Written and validated, not applied.

```bash
make install                                   # CPU torch + runtime and dev dependencies
python run_pipeline.py --seed 44               # trains and caches the two-tower weights the service uses
make artifacts                                 # offline batch job -> artifacts/
make eval                                      # replay the test set through the served path
make serve                                     # http://localhost:8000/recommend/0?n=10
make loadtest                                  # results/load_test.{json,md}
docker compose up --build                      # same API, Redis online store, on :8080
```

Deploying to Cloud Run (needs a GCP project; this has not been run):
```bash
cd infra/terraform && cp terraform.tfvars.example terraform.tfvars    # set project_id
terraform init && terraform apply -target=google_artifact_registry_repository.images
docker build -t $(terraform output -raw image) ../.. && docker push $(terraform output -raw image)
terraform apply
```

## Run it
```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # .venv/bin on macOS/Linux; torch CPU wheel: --index-url https://download.pytorch.org/whl/cpu

.venv/Scripts/python -m pytest tests                          # 34 tests (17 for serving), about 1 min
.venv/Scripts/python run_pipeline.py                          # leave-last-5, seed 42 (about 15-20 min on CPU)
.venv/Scripts/python run_pipeline.py --seed 43                # more seeds
.venv/Scripts/python run_pipeline.py --protocol global        # global time split
.venv/Scripts/python run_pipeline.py --min-rating 4           # ratings >= 4 as positives
.venv/Scripts/python run_pipeline.py --reuse-stage1           # reuse cached two-tower weights
.venv/Scripts/python scripts/benchmark_serving.py --run last_k_minr1_seed43   # latency + ANN benchmark
.venv/Scripts/python scripts/make_report.py                   # seed summary, segments, figures
```
Each run writes to `results/runs/<protocol>_minr<r>_seed<s>/`:
- `metrics_test.csv` and `metrics_val_holdout.csv`
- `results.json`, with the chosen hyperparameters, candidate recall per source, and paired comparisons
- `feature_importance.csv`
- `ranker.txt`

The dataset downloads automatically. A full run peaks at a few GB of RAM.

**H&M.** Download the Kaggle competition's `articles.csv`, `customers.csv` and
`transactions_train.csv` into `~/data/hm`, or set `HM_DATA` to another directory. The
first run compacts them into `hm_compact.npz`.
```bash
.venv/Scripts/python run_hm.py --smoke            # 4-week window, 1 epoch, 2 training weeks, 3,000 users: about 5 min
.venv/Scripts/python run_hm.py                    # full run: 3 training weeks, about 90 min on CPU the first time
.venv/Scripts/python run_hm.py --smoke --no-logq  # two-tower without the logQ correction
.venv/Scripts/python run_hm.py --train-weeks 1    # rankers trained on the validation week only
```
Results go to `results/hm/` (same files as above, with MAP@12). Each stage's two-tower weights
are cached in `cache/` by the stage's start day, so reruns skip training.

## Layout
```
recsys/data.py          load ML-1M, leave-last-k and global time-split protocols
recsys/two_tower.py     stage 1 model, training, retrieval
recsys/candidates.py    multi-source candidate merge (two-tower ∪ EASE) with per-source score/rank
recsys/features.py      FeatureStore: offline precompute, online transform
recsys/ranker.py        LightGBM LambdaRank, validation-based variant selection
recsys/baselines.py     Popularity, Item-kNN, EASE
recsys/metrics.py       Recall@K, NDCG@K, paired bootstrap
recsys/hm_data.py       H&M loading, compaction, weekly stages
recsys/hm_model.py      H&M two-tower towers (catalog attributes, no customer-ID embedding)
recsys/hm_features.py   H&M candidate sources (two-tower, EASE, re-buy, popular) and ranker features
run_pipeline.py         end-to-end experiment (MovieLens)
run_hm.py               end-to-end experiment (H&M)
scripts/                serving benchmark, report and figures
serving/                offline artifact build, Feast feature repo, online recommender, FastAPI app
loadtest/               Locust load test and runner
infra/terraform/        Cloud Run deployment (not applied)
tests/                  unit tests (metrics, split leakage, history gathering, baselines, features, candidate merge,
                        reranking) and serving tests (feature parity, API, concurrency)
RESULTS.md              full results, ablations, caveats
AB_TEST_PLAN.md         online experiment design
```

## Limits and scaling

What the served system is, and isn't, so the numbers above aren't read as more than they are:

- **The served model is MovieLens-1M** (3.7k items). The H&M results are offline only. The
  serving code would not take H&M as is: EASE's item-item matrix is dense, n² float32, which is
  55 MB at 3.7k items but about 44 GB at H&M's 105k, and each uvicorn worker loads its own copy.
  At that size EASE needs a sparsified B or its candidates precomputed offline, and retrieval
  needs an ANN index (benchmarked above, not wired in).
- **Features are as fresh as the last batch build.** The seen-item filter and recency features
  come from the build's snapshot, so an item consumed since then can still be recommended.
  This is online inference on batch features; fresh features need an event stream updating the
  online store.
- **Users unknown at training time get popular items,** even if they have history since: the
  user tower has a per-user ID embedding. A history-only user tower would remove that.
- **Nothing is logged yet about what was shown.** Without exposure logs there is no feedback
  loop for the next model and no way to run [`AB_TEST_PLAN.md`](AB_TEST_PLAN.md).
- **Not deployed.** The Terraform is validated but has never been applied, so cold-start time,
  image size limits and real network latency on Cloud Run are untested.

## Next steps
1. **Sequential user tower** (SASRec-style): test whether it absorbs the recency lift the
   GBM gets today, and whether it closes the two-tower model's gap on the global split.
2. **Faster GBM:** cap the number of trees, or compile the model (treelite), to cut the
   6 ms scoring step. Also try scoring fewer candidates, such as the top 150 per source.
3. **Scalable EASE:** sparsify B, or precompute EASE candidates offline, before moving to
   a catalog of 100k+ items.
4. **H&M retrieval recall:** the four-source union finds only 19.0% of purchases. Add more
   sources (items bought together with recent purchases, trending items by age group), and
   run more seeds. Tuning EASE λ further won't help: λ = 50 is an interior optimum of a grid
   from 0.2 to 3200.
