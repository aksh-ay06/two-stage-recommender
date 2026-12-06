# Design notes

This file records *why* the system looks the way it does: the questions I set, the rules I evaluated under, the choices that followed from the evidence, and the things that turned out to be wrong. The numbers are in [`RESULTS.md`](RESULTS.md); how to run things is in the [README](README.md).

## The question

Does a retrieve-then-rank system beat strong, properly tuned simple baselines, and if so, *where does the lift come from*? A headline number against an untuned baseline wasn't the goal. Every design decision below was judged against that question.

## Evaluation rules (set before the modelling)

These rules came first, and most of the later decisions were forced by them.

1. **Decisions are made on validation only.** Baseline hyperparameters, the ranker variant, the candidate pool and early stopping are all chosen on validation. Test is scored once, after that, and only reported.
2. **Ranker selection gets its own held-out users.** Validation users are split 80/20: 80% train the LightGBM rankers, and 20% (the ranker-holdout users) do early stopping and pick between six variants. Choosing a ranker on the users it trained on would reward overfitting.
3. **Baselines are tuned until the optimum is inside the grid.** A baseline whose best value sits on the edge of its grid hasn't been tuned. That's why the EASE λ grid on H&M was extended down to 0.2. λ = 50 turned out to be an interior optimum, so EASE's weakness there isn't a tuning artefact.
4. **Every comparison has a confidence interval.** A paired bootstrap over users (2,000 resamples) is used, plus three seeds where the compute allowed. A lift without an interval isn't reported as a win.
5. **More than one evaluation protocol.** Leave-last-5 per user is the common setup, but it leaks future information across users, so I added a **global time split** (one clock for everyone) and a **ratings ≥ 4** protocol (a rating isn't the same as liking an item). A design that only wins under one of them isn't robust.
6. **A second, real dataset.** MovieLens is small and well studied, so the same design is repeated on H&M purchases (31.8M transactions, 105k articles) with Kaggle-style weekly splits.

## Architecture decisions

### Two stages: retrieve ~300, rerank with a GBM
Scoring every item with a feature-rich model is too slow, and a single embedding model can't use per-pair features like "similarity to the last 5 items". So a cheap retriever narrows the catalogue and a LightGBM LambdaRank model reranks the candidates. LambdaRank was chosen because it optimizes the ranking metric directly and gives feature importances to explain where the lift comes from.

### Two-tower retriever with a logQ correction
In-batch softmax uses other users' positives as negatives, so popular items get penalized too often. The logQ correction offsets that. Without it on the H&M smoke run, two-tower recall collapsed from 9.5% to 0.7%. The user tower's history only includes items *before* the target, so the target can't leak into its own input.

### A second candidate source (EASE), added because the first design failed
The first version retrieved with the two-tower model only. On the global time split it **lost to tuned EASE by 10.7%**. Two fixes were possible:

- **Add EASE scores as ranker features.** The cheaper fix. It helped (0.2539 → 0.2701 NDCG@10), but it was still below EASE (0.2836).
- **Add EASE's candidates.** Candidate recall went from 0.317 (two-tower) to 0.487 (union), and the system moved to +6.7% [+2.2, +11.4] over EASE.

The conclusion is that retrieval was the bottleneck, not ranking. That changed the system to its current shape: every candidate carries both sources' score and rank, and a source that didn't retrieve an item gives it rank 200.

### Ablations to find where the lift comes from
I didn't want to just report "the GBM is better". I ran ablations by feature group:

- Recency similarities are the most important group (removing them costs 17%). On their own as a heuristic, though, they are 23% *worse* than the two-tower order. The GBM needs them as one input among several.
- Under leave-last-5, EASE mostly helps as a *feature* (+12%) rather than as a *source* (+3%). On the global split and on H&M it's the reverse. Candidates matter more than features there.
- On H&M the two-tower model is useful as a *source* (highest recall of the four, 9.3%) but useless as a *ranker feature* (−0.5% [−1.7, +0.6] without it). So it stays in for retrieval only.

### One `FeatureStore` for training and serving
Training/serving skew is the usual way recommenders break in production. Features are computed by the same `FeatureStore` code offline and at request time (`transform()`). A unit test checks that online and offline features are identical. Replaying all 6,040 test users through the API reproduces the offline metrics exactly.

## Decision log: what was wrong and how it was found

| What I found | How | What changed |
|---|---|---|
| A `user_occ` (occupation) feature made validation NDCG worse (0.1974 → 0.1901) | Ranker-holdout comparison; early stopping fired at 74 trees instead of 152 | Removed. A feature that is constant within a user lets the ranker overfit. The pipeline now applies this rule to every variant. |
| The single-source system lost to EASE on the global split | The stricter protocol (rule 5) | Multi-source retrieval (see above) |
| The H&M test stage reused the validation-stage two-tower, which had never seen 13.4% of test-week purchases | Checking what share of test purchases each source *could* retrieve | One two-tower per stage |
| ...but that fix did *not* move the system. The real gain came from training rankers on 3 weeks instead of 1 (+7% MAP@12, the biggest single improvement) | Re-running with `--train-weeks 1` to separate the two changes | Rankers train on 3 weeks by default. The lift over the strongest baseline went from +15.0% to +21.8%. |
| On H&M, the strongest baseline is "re-buy, then popular", not EASE or the two-tower | Adding simple baselines before claiming a win | The headline is reported against the hardest baseline |
| Concurrent requests failed with `sqlite3.InterfaceError` | The first load test | One Feast client per thread, plus a regression test that fails without the fix |
| Artifacts from different builds could be mixed in the Redis setup | Thinking through the deploy path where features are loaded by a separate job | A `build_id` on every artifact and feature row; the service refuses to start, or falls back, on a mismatch; builds are swapped in atomically |

## Serving design

- **Always answer.** `/recommend` returns a list in every case, and a `source` field says whether it's the model, a cold-start popular list, or a fallback (with a reason). An empty response is worse than a popular list.
- **Bounded waits.** Feature reads run on their own thread pool with a 100 ms deadline, so a hung online store can't tie up the API's threads.
- **Fail at startup, not at request time.** The service refuses to start if the online store is empty, the item features come from another build, or the ranker expects features the transform doesn't produce.
- **Capacity from measurement.** Two workers saturate at about four requests in flight, so Cloud Run is set to four concurrent requests per instance and scales out after that.

## What's still open

- **Retrieval caps everything on H&M.** The four-source union contains only 19% of what users buy, so no ranker on these candidates can exceed that. More candidate sources (items bought together, sequential models) are the next lever, not more ranker tuning.
- **Offline labels aren't impressions.** "Rated" or "bought" isn't "clicked when shown". The service doesn't log what it showed yet, so the [A/B plan](AB_TEST_PLAN.md) can't run.
- **One seed on H&M and the stricter protocols.** The confidence intervals cover variation across users, not across training runs.
- **EASE doesn't scale.** Its dense item-item matrix is 55 MB on MovieLens and about 44 GB on H&M. Serving H&M would need a sparse or precomputed EASE.

## How this was built

The code was written with Claude Code (the commits are co-authored). My part was the research direction: setting the question and the evaluation rules above, deciding which experiments to run next based on each result, catching evaluation problems (the protocol leak, the stale H&M two-tower, untuned baselines), and deciding what to keep or remove. The decision log above is that process in order. The git history follows it commit by commit, starting with `abd1f8d` (single-source MovieLens).
