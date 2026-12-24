# Soft Relative Recency & Vectorized CPU Serving Evaluation (2026-12)

> Reproducible verification report for `fanji_rec` single-pass soft relative recency (`half_life_years=1.0`, `floor=0.50`), vectorized `ed_res` / `Core23Engine` sparse scoring, and formal evaluation loop timestamp parity. All metrics below are generated verbatim from [`research/results/recency_202612/eval_recency_202612.json`](../results/recency_202612/eval_recency_202612.json) via the production `Core30ServingEngine.recommend_one()` path (zero duplicated CF scoring logic).

## 1. Reproducibility & Inputs

- **Command** (run from `fanji-recommendation` root):
  ```bash
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
    python research/src/eval_recency_202612.py \
      --work-dir ../research/_rec_v3_work \
      --out-json research/results/recency_202612/eval_recency_202612.json
  ```
- **Evaluated baseline git HEAD**: `32625e9c0c34f669fe023d8aaf755bed425cc59e` (before the three review-driven fixes below; scoring math is identical on clean catalogs with zero duplicate tags/creators).
- **Environment**: Python `3.12.13`, NumPy `2.5.5`, SciPy `1.18.1`, `Windows-11-10.0.26300-SP0`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`.
- **Serving config**: `algorithm="pareto"`, `top_k=20`, `budget=500`, `baseline_off` (`inference_recency_half_life_years=0.0`) vs `shipped_hl1y_f50` (`inference_recency_half_life_years=1.0`, `inference_recency_floor=0.50`).
- **Frozen catalog**: `vectorVersion=1796175844012`, `n_items=31483`, `base.sha256=b4ca88705c47048198052fad59506d0ed18c02a3c139b4a0f564dc6fd4c3ed7a`.
- **Frozen pack manifest SHA-256**:
  - `core30_fresh2026_fp16`: `82d24aa9ecb4df9bccbc94f8798e930875348c96b362af8a35a9be231e500887`
  - `core30_mixed2026_fp16`: `8c5bceba67a51b3fe55917db29bffb94f0a1720f297f958efbd731f318e8ce3f`
  - `core30_tcut2022_fp16`: `b9d9df95d75dbdc6876df8a6ba3cbc949d160f915be111938722766aaa1361ab`
- **Duplicate tag/creator audit**:
  - Frozen catalog `1796175844012` (`n=31483`): `dup_tags=0`, `dup_creators=0`.
  - Live `sim-cloud` catalog `1797989864289` (`n=31699`): `dup_tags=0`, `dup_creators=0`.
  - `Core23Engine.__init__` now applies `np.unique` defensively so legacy equivalence (`0.5` rather than `1.0` on duplicated tags/creators) holds even if a future catalog contains duplicates.
- **Formal eval parity**: `research/src/p3_01_e2e_freeze_verification.py` now passes `timestamps=u.history_timestamps, now_ts=u.eval_now_ts` in both `benchmark_engine()`'s main loop and its 20-user determinism check.

## 2. Summary Across Three Zero-Leakage Benchmarks

| Track | N | Overall NDCG@20 (`base → shipped`) | Overall Hit@20 | Dual-Time NDCG@20 | Shifted Recent Hit@20 | Stable NDCG@20 | Old-Aligned NDCG@20 (`duOldN`) | Full-20 / Invariants |
|---|---:|---|---|---|---|---|---|---|
| Track B Fresh 2026 (`T_cut=2026-06-01`) | 2,473 | `0.094076 → 0.097481` (**+3.62%**, 95% CI `[+0.002518, +0.004377]`, `p=0.0`) | `0.5896 → 0.5989` (+1.58%, `p=0.006`) | `0.074037 → 0.081792` (**+10.48%**, `p=0.03`) | `0.2273 → 0.2955` (+30.00%, `p=0.084`) | `0.067762 → 0.068325` (+0.83%, `p=0.938`) | `0.071306 → 0.064644` (**−9.34%**, `p=0.126`) | `2473/2473`, `0` violations |
| Track B Mixed 2026 (`T_cut=2026-06-01`) | 2,473 | `0.093846 → 0.096895` (**+3.25%**, 95% CI `[+0.002105, +0.003950]`, `p=0.0`) | `0.5863 → 0.5960` (+1.66%, `p=0.0`) | `0.068975 → 0.076454` (**+10.84%**, `p=0.026`) | `0.3191 → 0.3191` (+0.00%, `p=1.0`) | `0.064938 → 0.065081` (+0.22%, `p=0.948`) | `0.059341 → 0.055313` (**−6.79%**, `p=0.216`) | `2473/2473`, `0` violations |
| Track A Bangumi15M (`T_cut=2022-07-01`) | 5,000 | `0.116039 → 0.121970` (**+5.11%**, 95% CI `[+0.004949, +0.006907]`, `p=0.0`) | `0.6138 → 0.6264` (+2.05%, `p=0.0`) | `0.095050 → 0.119932` (**+26.18%**, `p=0.0`) | `0.2710 → 0.4452` (**+64.29%**, `p=0.0`) | `0.123851 → 0.139388` (+12.55%, `p=0.0`) | `0.103760 → 0.103890` (+0.13%, `p=0.96`) | `5000/5000`, `0` violations |

> **Honest Tradeoff Disclosure (`duOldN`)**: On Track A (`N=5,000`), old-aligned NDCG@20 is neutral (`+0.13%`, `p=0.96`). On Track B (`N=2,473`, `dual_all_old_aligned` has `n=119` Fresh / `n=116` Mixed), soft recency shows a negative point estimate (`−9.34%` Fresh, `−6.79%` Mixed), though both 95% bootstrap CIs cross zero (`p=0.126`, `p=0.216`). Overall, active, heavy, unseen-fold-in, and dual-time NDCG@20 all improve significantly on all three tracks.

## 3. Per-Cohort Breakdown (`baseline_off → shipped_hl1y_f50`)

### 3.1 Track B Fresh 2026 (`T_cut=2026-06-01`, `N=2,473`)

| Cohort / Slice | n | NDCG@20 | Hit@20 | Notes |
|---|---:|---|---|---|
| `overall` | 2,473 | `0.094076 → 0.097481` (+3.62%) | `0.5896 → 0.5989` | `top20_overlap=18.8055` |
| `unseen_foldin` | 1,000 | `0.100841 → 0.104328` (+3.46%) | `0.6010 → 0.6140` | — |
| `cold_5_14` | 625 | `0.129151 → 0.129204` (+0.04%) | `0.6864 → 0.6848` | — |
| `medium_15_49` | 625 | `0.103631 → 0.105049` (+1.37%) | `0.6256 → 0.6288` | — |
| `active_50_199` | 625 | `0.087840 → 0.093019` (+5.90%) | `0.6064 → 0.6192` | — |
| `heavy_200+` | 598 | `0.053949 → 0.061079` (+13.22%) | `0.4331 → 0.4565` | — |
| `dual_time_all` | 134 | `0.0740 → 0.0818` (+10.48%) | `0.5522 → 0.5672` | `R20 0.0849 → 0.0888` |
| `dual_shifted` (`cos<=0.43`) | 47 | `0.0520 → 0.0641` (+23.24%) | `0.4255 → 0.5106` | `R20 0.0584 → 0.0671` |
| `dual_stable` (`cos>=0.5558`) | 47 | `0.0678 → 0.0683` (+0.83%) | `0.5532 → 0.5319` | `R20 0.0784 → 0.0735` |
| `non_dual_active` | 1,095 | `0.0715 → 0.0774` (+8.16%) | `0.5196 → 0.5379` | `p=0.0` |
| `dual_all_recent_aligned` | 128 | `0.0519 → 0.0645` | `0.3281 → 0.3516` | `R20 0.0651 → 0.0757` |
| `dual_all_old_aligned` | 119 | `0.0713 → 0.0646` (−9.34%) | `0.4538 → 0.4034` | `R20 0.1427 → 0.1200` |
| `dual_shifted_recent_aligned` | 44 | `0.0300 → 0.0462` | `0.2273 → 0.2955` | `R20 0.0375 → 0.0493` |
| `dual_shifted_old_aligned` | 41 | `0.0597 → 0.0588` | `0.3171 → 0.3171` | `R20 0.1009 → 0.0958` |

Auxiliary metrics: `NewH@20 0.2525 → 0.2536`, `Post23R@20 0.1123 → 0.1184`, `NicheR@20 0.0350 → 0.0370`, `Cov@20 0.0994 → 0.0988`, `ILD@20 0.5230 → 0.5231`.

### 3.2 Track B Mixed 2026 (`T_cut=2026-06-01`, `N=2,473`)

| Cohort / Slice | n | NDCG@20 | Hit@20 | Notes |
|---|---:|---|---|---|
| `overall` | 2,473 | `0.093846 → 0.096895` (+3.25%) | `0.5863 → 0.5960` | `top20_overlap=18.8059` |
| `unseen_foldin` | 1,000 | `0.100731 → 0.103799` (+3.05%) | `0.6000 → 0.6120` | — |
| `cold_5_14` | 625 | `0.125839 → 0.126311` (+0.38%) | `0.6752 → 0.6784` | — |
| `medium_15_49` | 625 | `0.102638 → 0.103218` (+0.57%) | `0.6368 → 0.6416` | — |
| `active_50_199` | 625 | `0.088671 → 0.092721` (+4.57%) | `0.5840 → 0.5936` | — |
| `heavy_200+` | 598 | `0.056630 → 0.063906` (+12.85%) | `0.4431 → 0.4649` | — |
| `dual_time_all` | 134 | `0.0690 → 0.0765` (+10.84%) | `0.5672 → 0.5672` | `R20 0.0814 → 0.0844` |
| `dual_shifted` (`cos<=0.2137`) | 47 | `0.0687 → 0.0761` (+10.75%) | `0.5957 → 0.6170` | `R20 0.0796 → 0.0832` |
| `dual_stable` (`cos>=0.3719`) | 47 | `0.0649 → 0.0651` (+0.22%) | `0.5532 → 0.5532` | `R20 0.0725 → 0.0753` |
| `non_dual_active` | 1,095 | `0.0737 → 0.0791` (+7.22%) | `0.5114 → 0.5288` | `p=0.0` |
| `dual_all_recent_aligned` | 127 | `0.0492 → 0.0623` | `0.3228 → 0.3386` | `R20 0.0664 → 0.0761` |
| `dual_all_old_aligned` | 116 | `0.0593 → 0.0553` (−6.79%) | `0.4310 → 0.4052` | `R20 0.0960 → 0.0910` |
| `dual_shifted_recent_aligned` | 47 | `0.0494 → 0.0636` | `0.3191 → 0.3191` | `R20 0.0620 → 0.0741` |
| `dual_shifted_old_aligned` | 45 | `0.0535 → 0.0507` | `0.3778 → 0.4000` | `R20 0.0888 → 0.0898` |

Auxiliary metrics: `NewH@20 0.2507 → 0.2461`, `Post23R@20 0.1093 → 0.1129`, `NicheR@20 0.0471 → 0.0462`, `Cov@20 0.1050 → 0.1036`, `ILD@20 0.5236 → 0.5237`.

### 3.3 Track A Bangumi15M (`T_cut=2022-07-01`, `N=5,000`)

| Cohort / Slice | n | NDCG@20 | Hit@20 | Notes |
|---|---:|---|---|---|
| `overall` | 5,000 | `0.116039 → 0.121970` (+5.11%) | `0.6138 → 0.6264` | `top20_overlap=18.6152` |
| `unseen_foldin` | 2,000 | `0.117074 → 0.122587` (+4.71%) | `0.6155 → 0.6290` | — |
| `cold_5_14` | 1,250 | `0.139815 → 0.140177` (+0.26%) | `0.5656 → 0.5624` | — |
| `medium_15_49` | 1,250 | `0.128140 → 0.130233` (+1.63%) | `0.6352 → 0.6328` | — |
| `active_50_199` | 1,250 | `0.112477 → 0.119265` (+6.04%) | `0.6520 → 0.6656` | — |
| `heavy_200+` | 1,250 | `0.083725 → 0.098206` (+17.30%) | `0.6024 → 0.6448` | — |
| `dual_time_all` | 444 | `0.0950 → 0.1199` (+26.18%) | `0.6779 → 0.7477` | `R20 0.1030 → 0.1264` |
| `dual_shifted` (`cos<=0.2304`) | 156 | `0.0723 → 0.1071` (+48.22%) | `0.6154 → 0.7115` | `R20 0.0831 → 0.1133` |
| `dual_stable` (`cos>=0.3585`) | 156 | `0.1239 → 0.1394` (+12.55%) | `0.7500 → 0.7756` | `R20 0.1282 → 0.1469` |
| `non_dual_active` | 2,066 | `0.0989 → 0.1065` (+7.72%) | `0.6167 → 0.6360` | `p=0.0` |
| `dual_all_recent_aligned` | 437 | `0.0485 → 0.0852` | `0.3249 → 0.4760` | `R20 0.0673 → 0.1123` |
| `dual_all_old_aligned` | 420 | `0.1038 → 0.1039` (+0.13%) | `0.5571 → 0.5500` | `R20 0.1498 → 0.1488` |
| `dual_shifted_recent_aligned` | 155 | `0.0403 → 0.0895` | `0.2710 → 0.4452` | `R20 0.0593 → 0.1160` |
| `dual_shifted_old_aligned` | 150 | `0.0749 → 0.0762` | `0.5000 → 0.5000` | `R20 0.1129 → 0.1152` |

Auxiliary metrics: `NewH@20 0.3885 → 0.4039`, `NicheR@20 0.0593 → 0.0616`, `Cov@20 0.1053 → 0.1040`, `ILD@20 0.5333 → 0.5332`.

## 4. End-to-End CPU Latency & Undated Neutrality

Measured with the real `fanji_rec.core23.Core23Engine` (sparse CSR matvecs + `B=500` + Pareto), `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`. `ed_res` loop vs vectorized CSR `max_abs_diff = 5.96e-07`.

| Benchmark | n | Legacy Unvectorized (`hl=0.0`) mean / P50 / P95 / P99 (ms) | Shipped Vectorized (`hl=1.0, floor=0.50`) mean / P50 / P95 / P99 (ms) |
|---|---:|---|---|
| `stratified_200_1thread` | 200 | `25.90 / 26.12 / 34.22 / 41.95` | `28.04 / 27.62 / 39.63 / 44.60` |
| `dual_time_1thread` | 134 | `33.85 / 31.96 / 44.20 / 48.41` | `44.62 / 43.87 / 58.75 / 74.52` |
| `dual_time_4threads` (`MAX_CONCURRENT_INFERENCE=4`) | 134 | `219.57 / 225.72 / 268.66 / 307.44` | `138.63 / 135.43 / 209.20 / 220.59` |

- Under **4-thread concurrency** (matching the server's `MAX_CONCURRENT_INFERENCE=4`), removing the Python `ed_res` loop cuts GIL contention: **P50 drops 40.0%** (`225.72 → 135.43 ms`), **P95 drops 22.1%** (`268.66 → 209.20 ms`), **P99 drops 28.2%** (`307.44 → 220.59 ms`).
- On **single-thread** heavy `dual_time` histories, `w @ engine.ed_res[idxs]` allocates a temporary CSR slice and is slower than the raw `indptr` loop (`31.96 → 43.87 ms` P50), though still well under typical interactive latency budgets. A future micro-optimization could replace `ed_res[idxs]` with `np.add.at` or an uncopied sparse slice if single-thread heavy-history latency becomes a bottleneck.
- **Undated public preset neutrality**: `6/6` `SAMPLE_PERSONAS` (`scifi_thriller`, `slice_of_life`, `recent_seasonal`, `arthouse_niche`, `romance_drama`, `shonen_adventure`) produce **exact identical** top-20 lists with decay disabled vs enabled.
