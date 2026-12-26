# Pareto discovery and weekly review

## Serving experiment

Opt in with `discoveryBatch` (integer 0–1023) on Pareto `/recommend` with topK 20. The server echoes the batch number. Omitting the field retains exact Web comparison semantics. Older servers omit the echo and the client keeps the prior snapshot on advance. Enable the compatible engine before client rollout. No new pack, trained parameter or fusion coefficient is required.

The first window starts with the original Pareto 20. Fill the remaining catalog in descending blended order after eligibility, history, mainline, series and fingerprint rules. Later disjoint 24-entry windows reuse Pareto quotas and MMR locally. With sufficient supply, retain the first 18 in order, draw two distinct labelled slots uniformly from positions 4–20, sample one of the remaining six and sample a random eligible canonical entry. The latter excludes the ranked prefix, entered series, history and positive normalized content or fusion scores. This operational definition of outside interest is a proxy. Cold starts have no personal profile. The client excludes past batches locally, including any earlier random picks.

The signed claim contains model, work, algorithm, source, policy, one-based server position, recall route, arm, joint candidate and server-slot probability (v2), rounded fusion and content scores, long-tail and recent flags. Probability precedes device filtering. For full windows each exploration item has probability 1/(17 × pool size) at a given slot. A main item keeps its relative order, so its slot probability is the fraction of slot pairs placing the required number before it. The first three have probability 1. Short windows shrink the sample space. V1 fixed slots retain their old semantics. Never treat selection as a probability of viewing. The legacy six-field claim still votes. A seven-field claim supports batched `card_visible` (1–20 tokens). Only the full feedback surface reports visibility. Unseen generated cards create no record. One random assessment key deduplicates each card, independent of account or request. The first visible UTC day is immutable, a successful vote implies visibility, edits replace the prior vote atomically. Client visibility delivery is best effort. No profile, device identity, batch identifier or item history belongs in the feedback store.

## Weekly research input

Run in the restricted service environment against the live database or a consistent SQLite backup. Pass the Monday UTC date. Redirect stdout to a private versioned artifact. Recompute the prior week after the seven-day voting window closes. Never export the database, signing metadata, tokens or event keys.

```sh
python -m fanji_rec.weekly /path/to/feedback.sqlite3 2026-12-21 > discovery-week.json
```

Schema 2 groups by model, policy and arm. Each axis is a separate marginal breakdown. Use only `axis=all` for totals. `share` is that bucket's fraction of arm exposures. `response` measures rating participation. `acceptance` is the two positive votes divided by all four votes and is null with zero ratings. Track neutral, explicit negative and unrated separately. Historical votes lacking visibility evidence cannot populate these cohorts.

- Compare match, edge and outside with counts and position bias visible. Compare actual display ranks separately from server slots. Device filtering, scroll depth and self-selection still prevent causal claims.
- Check positives at nonpositive content or fusion scores for missed interests. Compare deep Pareto with first-window Pareto before expanding recall.
- Long-tail discovery is exposure share for works with fewer than 2,000 ratings. Recent releases premiered in the prior 90 UTC days including today. Missing dates are -1. Check positive yield per exposure as well as acceptance.
- Propose changes only with adequate rated samples and paired offline evidence. Review exploration allocation, recall depth and fusion separately. No automatic promotion or retraining.

### Scheduled artifacts and implicit outcomes

`fanji-rec-weekly.timer` runs Mondays at 00:15 UTC, with missed-run recovery. The oneshot atomically replaces `/var/lib/fanji-rec-core/weekly/YYYY-MM-DD.json` for each of the two preceding Monday dates. The older file is final after the token window closes. An empty cohort list means no eligible exposure. Read a single file locally as the service account or via the established restricted SSH session without database access. No public download route.

The client supplies parallel one-based post-filter `positions` and a boolean `eligible` on visibility batches. Missing display position is bucket 0. The signed slot is never overwritten. Only eligible visible app cards accept `{kind: "card_action", feedbackToken, action}`. Detail is a bit. The latest state wins and clear retracts it. Explicit rating and implicit outcomes have separate denominators. `positive_rating_rate` uses rated cards. `detail_click_rate` and `collection_conversion_rate` divide by implicit-eligible visible cards. Conversion counts wish, doing and collect, excluding dropped. Missing denominators are null. Compare the same model, policy and arm, using axis=all once per cohort.

## Independent review, 2026-12-27

Run `python research/src/eval_discovery.py /path/to/_rec_v3_work --independent` with the same thread limits. Exclude all 128 earlier profiles by user index, sample 256 with seed 122702, use paired RNG per profile. Same 2022 cutoff pack, series targets and catalog, 138 profiles with tail targets. First-window results:

| Arm | Recall@20 | NDCG@20 | Tail recall | Unique items | Mean stage 1 | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Original Pareto | .15282 | .12327 | .08068 | 982 | 229.1 | 51.44 |
| Mixed v2 | .14487 | .11913 | .06618 | 1172 | 229.1 | 53.25 |
| Mixed, budget 800 | .15889 | .12861 | .03961 | 1068 | 578.6 | 53.82 |
| Mixed, content +5 pp | .15136 | .12237 | .08309 | 1163 | 229.1 | 58.87 |

Broader recall improved overall hit quality at a cost to tail recall. Extra content weight warrants replication. Both variants are offline-only, with the frozen model and production weights untouched. These samples are independent of the earlier allocation study, drawn from the same historical benchmark. No inference about live satisfaction follows.

## Original v1 reproduction and baseline

Use the existing trusted Track A temporal assets and a SHA-verified pack. From repository root with single-thread BLAS run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python research/src/eval_discovery.py /path/to/_rec_v3_work /path/to/core30-v3.0.0-fresh202612
```

Catalog 1796175844012, 31,483 entries. Paired whole-series holdout, frozen 2022 cut, 128 sampled profiles, seed 42, sampler seed 20261226. Mean Recall@20 changed from 0.13487 to 0.12997, EmbeddingGemma mean pairwise cosine distance from 0.55278 to 0.56014. Top three retained. Median/p95 engine ms changed from 27.67/49.91 to 28.41/54.87. This is a relevance cost, not evidence of higher user satisfaction.

On 12 fixed histories over ten consecutive windows using fresh202612, the fraction already returned across all slots fell from 90% to 0%, distance rose from 0.54304 to 0.56142 and median/p95 ms changed from 22.63/92.75 to 26.10/99.14. The fixed baseline recomputes the same Top 20. Cached redisplay itself has no inference cost. This second track measures load and diversity only. It does not establish production latency or independent relevance. Results are exploratory. Confirm on an untouched sample before any promotion.
