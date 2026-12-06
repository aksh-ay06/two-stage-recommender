# Two-stage recommender

[![CI](https://github.com/aksh-ay06/two-stage-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/aksh-ay06/two-stage-recommender/actions/workflows/ci.yml)

A retrieve-then-rank recommender. A PyTorch two-tower model and a closed-form EASE model each retrieve 200 items per user, and a LightGBM LambdaRank model reranks the union (about 310 items) using 38 features. I evaluated it on MovieLens-1M (1M ratings, 6,040 users, 3,706 movies) against tuned baselines, and then repeated it on the H&M Kaggle data (31.8M purchases, 1.37M customers, 105k articles).

The MovieLens model is also served as a FastAPI service backed by a Feast feature store. The H&M model is offline only. A write-up is on [my site](https://akshayxcode.com/projects/two-stage-recommender), the full results are in [`RESULTS.md`](RESULTS.md), and the design decisions, dead ends and how the project was built are in [`DESIGN.md`](DESIGN.md).

## Results on MovieLens-1M

NDCG@10 on the test set:

| Protocol | Two-tower | EASE (tuned) | Two-tower cands + GBM | Two-stage | vs two-tower | vs EASE |
|---|---|---|---|---|---|---|
| Leave-last-5, 3 seeds | 0.113 | 0.071 | 0.139 | 0.158 | +36% to +43% | +117% to +126% |
| Ratings ≥ 4 only | 0.086 | 0.072 | 0.114 | 0.130 | +50% | +80% |
| Global time split | 0.187 | 0.284 | 0.254 | 0.303 | +62% | +6.7% [+2.2, +11.4] |

"Two-tower cands + GBM" is my first version, which only used two-tower candidates. Adding EASE as a second source improves on it by 12–19% in every run.

![NDCG@K](results/figures/ndcg_at_k.png)

Every choice, including which candidate pool to use, was made on held-out validation users before the test set was scored. Confidence intervals come from a paired bootstrap over users.

Some observations:

- The two retrievers find fairly different items. Under leave-last-5 their union contains 74.5% of the held-out items, against 62.7% for the two-tower alone. On the global split it is 48.7% against 31.7%.
- On the global split the single-source version lost to EASE by 10.7%. Adding EASE scores as ranker features did not fix that; adding EASE candidates did.
- Under leave-last-5, EASE helps more as a feature (+12% on the same candidates) than as a source (another +3%).
- Recency features are the most useful group. Removing them costs 17%, but ranking by recency alone is 23% worse than the two-tower order.
- The reranker raises NDCG@10 by 40% over the two-tower order without making the lists much more popular: 65% of recommended items come from the top 10% most popular, against 63% for the two-tower and 87% for EASE ([`RESULTS.md` §8](RESULTS.md#8-coverage-popularity-and-diversity-movielens-leave-last-5-seed-44)).
- A request takes 8 ms at p50 and 17 ms at p99 on one CPU thread, and the GBM is about 75% of that. Brute-force retrieval is fine up to about 50k items. At 1M items, FAISS HNSW is 5× faster at 97.6% recall.

## H&M

The same design on the H&M data, with weekly splits as in the Kaggle competition. Test is the last week (2020-09-16 to 22), validation is the week before, and the rankers also train on the two weeks before that. Each stage uses a 12-week history window and has its own two-tower model. Candidates come from four sources (two-tower top 100, EASE top 50, the customer's past purchases and last week's best-sellers), about 163 articles per user.

Test results for the 49,219 test-week buyers with history, one seed:

| System | MAP@12 | Recall@12 | NDCG@12 |
|---|---|---|---|
| Popularity (last week) | 0.0091 | 0.0255 | 0.0161 |
| Re-buy, then popular | 0.0331 | 0.0634 | 0.0462 |
| EASE (tuned) | 0.0148 | 0.0394 | 0.0247 |
| Two-tower | 0.0076 | 0.0229 | 0.0140 |
| GBM on two-tower candidates | 0.0207 | 0.0419 | 0.0310 |
| Two-stage, four sources | 0.0404 | 0.0817 | 0.0581 |

The two-stage system beats re-buy-then-popular, the strongest baseline, by 21.8% on MAP@12 [+19.5, +24.3]. These scores are not comparable to the Kaggle leaderboard, which used a later week and included buyers with no history.

Training the rankers on three weeks instead of one raised MAP@12 by about 7%, more than any model change. The four-source union contains only 19.0% of what people buy, so retrieval is the bottleneck. The two-tower model ranks below last-week popularity on its own, but it has the highest recall of the four sources (9.3%). Its scores add nothing as ranker features (−0.5% [−1.7, +0.6] without them). Details are in [`RESULTS.md` §7](RESULTS.md#7-hm-105k-articles-real-purchases).

## Model

```
                         ┌─ user tower · item tower ─ dot product ─ top-200 ─┐
user history + profile ──┤                                                    ├─ union (~310) ─► FeatureStore.transform ─► LightGBM LambdaRank ─► top-K
                         └─ EASE: history · B (item-item) ─────────── top-200 ─┘
```

The user tower uses user ID, gender, age, occupation and the mean of the user's last 30 item embeddings. During training the history only includes items before the target, so the target can't leak into its own input. The item tower uses item ID, genres and a release-year bucket. Both output L2-normalized 64-dimensional vectors, and training uses in-batch softmax at temperature 0.05 with a logQ correction for popularity (`recsys/two_tower.py`).

`recsys/candidates.py` merges the two top-200 lists and gives each candidate both sources' score and rank (rank 200 if a source didn't retrieve it). `FeatureStore` in `recsys/features.py` computes user and item statistics offline, and `transform()` builds the pair features at request time. The features include the retriever scores and ranks, similarity to the user's last 5 items, item popularity, rating and age, user activity, and genre affinity. Validation users are split into ranker-train and ranker-holdout users; the holdout users are used for early stopping and to pick between six ranker variants.

The baselines (`recsys/baselines.py`) are popularity, item-kNN and EASE, tuned on grids where every selected value is inside the grid.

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
                 4. pair features         the training-time FeatureStore.transform
                 5. rank                  LightGBM LambdaRank → top n
               unknown user ──► popular items
               store down / slow / bad row ──► popular items, with a reason
```

Feature values are computed once, by the same `FeatureStore` code used in training, and written to Feast. The service calls the same `transform` on them. A unit test checks that online and offline features are identical, and replaying all 6,040 test users through the service gives the offline metrics exactly:

| Seed 44, 6,040 test users | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 |
|---|---|---|---|---|
| Offline pipeline (`results.json`) | 0.1608 | 0.1838 | 0.2020 | 0.2802 |
| Served (`serving/evaluate_served.py`) | 0.1608 | 0.1838 | 0.2020 | 0.2802 |

Load test with Locust (closed loop, 2% unknown users, `uvicorn --workers 2` and the load generator on the same 4-core laptop):

| Concurrency | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) | Failures |
|---:|---:|---:|---:|---:|---:|
| 1 | 95 | 9 | 14 | 18 | 0 |
| 4 | 161 | 23 | 31 | 37 | 0 |
| 16 | 102 | 100 | 130 | 170 | 0 |
| 32 | 146 | 180 | 330 | 470 | 0 |

Two workers saturate at about four requests in flight, so the Cloud Run config allows four concurrent requests per instance and scales out after that. The first load test also found a bug. Feast's SQLite store keeps one connection per client, FastAPI runs sync endpoints on a thread pool, and concurrent requests failed with `sqlite3.InterfaceError`. The service now uses one Feast client per thread, and `test_concurrent_requests_do_not_share_feast_connections` fails without that fix.

### Failure handling

`/recommend` always returns a list, and the `source` field says where it came from: `two-stage`, `popular` (cold start) or `fallback`, with a `fallback_reason`. Each case below is a test in `tests/test_serving.py`.

| Fault | Behaviour |
|---|---|
| Online store raises (Redis down, dropped table) | fallback, `feature_store_error` |
| Online store slower than `FEATURE_TIMEOUT_MS` (100 ms) | fallback, `feature_timeout`, after about 100 ms |
| No row for a known user (store emptied) | fallback, `missing_features` |
| Row fails validation (item ID out of range, NaN or missing values) | fallback, `invalid_features` |
| Row written by a different build | fallback, `stale_features` |
| Ranker raises | fallback, `ranking_error`, with the traceback logged |
| Empty online store, or item features from another build, at startup | refuses to start |
| Ranker expects features the transform doesn't produce | refuses to start |

Feature reads run on a separate pool of 8 threads with a deadline, so a hung store can't tie up the API's threads. Fallbacks are counted by reason (`recommend_fallbacks_total`) and responses by status (`http_responses_total`). `/healthz` only checks that the process is up. `/readyz` reads a real row through the same deadline and validation, and the Cloud Run startup probe and CI wait on it.

Each artifact build has a `build_id` that is written to `meta.json` and to every feature row. The service won't start if the item features come from another build, and it falls back if a user row does. This matters for the Redis setup, where the model is in the image but a separate `materialize` job loads the features. Builds are written to a temporary directory and only swapped in when complete, so a failed build leaves the old artifacts in place.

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

Each run writes `metrics_test.csv`, `metrics_val_holdout.csv`, `results.json`, `feature_importance.csv` and `ranker.txt` to `results/runs/<protocol>_minr<r>_seed<s>/`. The dataset downloads automatically, and a full run uses a few GB of RAM.

For H&M, put the competition's `articles.csv`, `customers.csv` and `transactions_train.csv` in `~/data/hm` (or set `HM_DATA`). The first run compacts them into `hm_compact.npz`.

```bash
.venv/Scripts/python run_hm.py --smoke            # 4-week window, 1 epoch, 3,000 users: about 5 min
.venv/Scripts/python run_hm.py                    # full run: about 90 min on CPU the first time
.venv/Scripts/python run_hm.py --smoke --no-logq  # two-tower without the logQ correction
.venv/Scripts/python run_hm.py --train-weeks 1    # rankers trained on the validation week only
```

Serving:

```bash
make install                     # CPU torch + runtime and dev dependencies
python run_pipeline.py --seed 44 # trains the two-tower weights the service uses
make artifacts                   # offline batch job -> artifacts/
make eval                        # replay the test set through the served path
make serve                       # http://localhost:8000/recommend/0?n=10
make loadtest                    # results/load_test.{json,md}
docker compose up --build        # same API with a Redis online store, on :8080
```

Deploying to Cloud Run needs a GCP project. I haven't run this:

```bash
cd infra/terraform && cp terraform.tfvars.example terraform.tfvars    # set project_id
terraform init && terraform apply -target=google_artifact_registry_repository.images
docker build -t $(terraform output -raw image) ../.. && docker push $(terraform output -raw image)
terraform apply
```

## Layout

```
recsys/data.py          load ML-1M, leave-last-k and global time-split protocols
recsys/two_tower.py     two-tower model, training, retrieval
recsys/candidates.py    candidate merge (two-tower ∪ EASE) with per-source score and rank
recsys/features.py      FeatureStore: offline precompute, online transform
recsys/ranker.py        LightGBM LambdaRank, variant selection on validation
recsys/baselines.py     popularity, item-kNN, EASE
recsys/metrics.py       Recall@K, NDCG@K, paired bootstrap
recsys/hm_*.py          H&M data, towers, candidate sources and features
run_pipeline.py         MovieLens experiment
run_hm.py               H&M experiment
scripts/                serving benchmark, report, figures, beyond-accuracy metrics
serving/                artifact build, Feast repo, online recommender, FastAPI app
loadtest/               Locust load test
infra/terraform/        Cloud Run deployment (not applied)
tests/                  model tests and serving tests (feature parity, API, concurrency, faults)
RESULTS.md              full results, ablations, caveats
DESIGN.md               design decisions, decision log, how it was built
AB_TEST_PLAN.md         online experiment design
```

## Limitations

- Only the MovieLens-1M model is served. EASE's item-item matrix is dense: 55 MB at 3.7k items, but about 44 GB at H&M's 105k, and each uvicorn worker loads its own copy. Serving H&M would need a sparse or precomputed EASE and an ANN index.
- Features are only as fresh as the last batch build, so an item a user consumed since then can still be recommended.
- Users that weren't in the training data get popular items even if they have history now, because the user tower has a per-user ID embedding.
- The service doesn't log what it showed yet, so there is no feedback loop and no way to run the [A/B test plan](AB_TEST_PLAN.md).
- The Terraform has never been applied, so cold starts and latency on Cloud Run are untested.

## Next steps

1. Try a sequential user tower (SASRec-style) and see whether it picks up the recency signal the GBM uses now.
2. Make the GBM cheaper: fewer trees, fewer candidates, or compiling it with treelite.
3. Make EASE scale, with a sparse B or offline candidates.
4. Add candidate sources for H&M, such as items often bought together with recent purchases, and run more seeds. More tuning of EASE λ won't help, since λ = 50 is already inside a grid from 0.2 to 3200.
