# Fanji Recommendation Core 3.0 (`fanji-recommendation`)

[![License](https://img.shields.io/badge/License-Apache_2.0-orange.svg)](LICENSE)
[![Live Web Lab](https://img.shields.io/badge/Live_Lab-GitHub_Pages-F97316?logo=github)](https://aana11.github.io/fanji-recommendation/)
[![Serving Runtime](https://img.shields.io/badge/Serving-Pure_NumPy%2FSciPy_(Zero_PyTorch)-0F172A)](#architecture)
[![Model Release](https://img.shields.io/badge/Model_Pack-core30--v3.0.0--fresh202612-16A34A)](https://github.com/Aana11/fanji-recommendation/releases)

**Fanji Recommendation Core 3.0** is an open-source, production-grade anime recommendation engine built for **local GPU training (RTX 5070) + lightweight pure-CPU serving (NumPy/SciPy only, zero PyTorch at inference time)**, featuring **EmbeddingGemma 256D zero-shot collaborative bridges**, **async catalog compatibility**, and **DCG-aware Pareto reranking**.

> **Live Web Recommendation Lab**: [https://aana11.github.io/fanji-recommendation/](https://aana11.github.io/fanji-recommendation/)
> Enter any public Bangumi username or numeric ID to compare **Core 2.3**, **EDLAE Compact**, **Mult-VAE++**, **ALS++**, **Hybrid**, and **Pareto (Core 3.0)** in real time, run blind A/B tests, explore similar anime, and inspect evidence-backed recommendation explanations.

---

## Key Highlights

- **3.34× Higher Ranking Accuracy**: On the strict zero-leakage historical temporal benchmark (`T_cut = 2022-07-01`, 5,000 test users, 935 untrained new anime), Core 3.0 improves `NDCG@20` from `0.0347` (Core 2.3 semantic baseline) to **`0.1160` (+234%)**, `Hit@20` from `0.2900` to **`0.6138`**, untrained new-anime `NewH@20` from `0.0880` to **`0.3885` (+341%)**, and long-tail `NicheR@20` by **10×** (`0.0059 → 0.0593`).
- **52× Model Compression & Zero-PyTorch Serving**: Compresses a 770 MB dense EDLAE matrix into 14.7 MB (`SVD-192 + Top-80 Sparse Residual`), packages all 3 collaborative models + 3 EmbeddingGemma zero-shot bridges into a **58.07 MB fp16 `core30-fp16-v2` pack**, loads in **0.41 s**, consumes **~254 MB RAM**, and serves cold-start end-to-end CPU inference in **~21 ms p50**.
- **Async Catalog & Zero-Shot New-Item Compatibility (`core30-fp16-v2`)**: Collaborative artifacts are keyed by canonical `subject_id` rather than positional array indices. When Bangumi Archive and EmbeddingGemma publish newly aired seasonal anime between retrains, the CPU server hot-reloads the new catalog without retraining and immediately scores brand-new anime through all 3 aligned EmbeddingGemma 256D Ridge bridges + Core 2.3.
- **Strict Privacy & License Isolation**: Collector scheduling state (`collector_state.sqlite3`) and anonymization salts remain strictly isolated on private infrastructure and are never committed or exported. The official public release (`core30-v3.0.0-fresh202612`) is trained **100% on self-maintained anonymized public Bangumi v0 aggregates** (20,047 users, 5.07M interactions, 100% 2024–2026 new-anime coverage) with zero third-party Kaggle dataset contamination.

---

## Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  1. Overseas Autonomous Data Maintenance (Pure Python Stdlib, < 60 MB RAM) │
│     Bangumi v0 API -> Weekly Incremental Early-Stop + 60-Day Reconciliation  │
│     [Collector Zone: private SQLite + salt] ──audit-boundary──> [.jsonl.gz]│
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │ pull audited anonymous shards only
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  2. Local GPU Training Workstation (RTX 5070 12GB, ~38s full training)     │
│     EDLAE Compact (52x) + Mult-VAE++ (Dual Pos/Neg) + ALS++ + 3 Bridges    │
│     ──> Core30ModelPack v2 (fp16, SHA-256, ~58 MB) ──> GitHub Releases     │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │ verified deploy + atomic symlink
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  3. Production CPU Serving Node (Pure NumPy/SciPy, Zero PyTorch, ~21ms)    │
│     Async Catalog Watcher (60s + SIGHUP) + Hot Reload + Instant Rollback   │
│     6 Algorithms + Blind A/B + Similar Anime + Explanations + Rate Limits  │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │ HTTPS JSON (CORS, zero user logs)
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  4. Public Web Recommendation Lab (GitHub Pages: web/)                     │
│     Live Bangumi Lookup · 6-Way Comparison · Blind Test · Similar Explorer │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## Formal Model & Research Benchmarks

### Active Production Release (`core30-v3.0.0-fresh202612`)

| Property | Value |
|---|---|
| Model Version | `core30-v3.0.0-fresh202612` (`core30-fp16-v2`) |
| Training Dataset | `fanji-fresh-202612-full` (`20,047` anonymous users, `4,805,787` pos + `269,629` neg interactions, `3y` half-life decay) |
| Active Collaborative Items (`≥5` interactions) | `14,209` anime (`100.0%` coverage on 2024–2026 anime with `≥100` ratings) |
| Semantic Catalog Alignment | `EmbeddingGemma 256D` (`31,483` anime, `29,034` non-NSFW, async `subject_id` remapping) |
| Training Time (RTX 5070) | `38.1 s` total (`EDLAE 5.1s`, `ALS++ 7.1s`, `Mult-VAE++ 23.6s`) |
| Pack Disk Size (`fp16`) | `58.07 MB` (`EDLAE 16.0 MB`, `Mult-VAE++ 37.9 MB`, `ALS++ 4.2 MB`) |
| Pure-CPU Load / RAM / p50 Latency | `0.41 s` / `253.8 MB` arrays / `20.96 ms` Pareto p50 |
| Quality Gate | Passed (`0` NSFW, `0` duplicate series, `0` sequel/entered leaks, `100%` deterministic) |

### Offline Research Benchmarks (Frozen Reproducible Baselines)

**Track A — Zero-Leakage Historical Cutoff (`T_cut = 2022-07-01`, 5,000 test users, 935 untrained new anime)**:

| Pipeline | Hit@20 | Recall@20 | NDCG@20 | Unseen N@20 | NewH@20 | NicheR@20 | Cov@20 | ILD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Core 2.3 Semantic Baseline (`B=300`) | 0.2900 | 0.0426 | 0.0347 | 0.0343 | 0.0880 | 0.0059 | 0.2174 | 0.4869 |
| Uncompressed 768D Day-0 Hybrid | 0.6040 | 0.1506 | 0.1159 | 0.1168 | 0.3509 | 0.0511 | 0.1043 | 0.5236 |
| Compressed `Adaptive_B500` | 0.5964 | 0.1466 | 0.1143 | 0.1155 | 0.3262 | 0.0439 | 0.0898 | 0.5230 |
| **Core 3.0 `Pareto_B500` (Default)** | **0.6138** | **0.1489** | **0.1160** | **0.1171** | **0.3885** | **0.0593** | **0.1053** | **0.5333** |

**Track B — Modern 2026-H2 Holdout (`T_cut = 2026-06-01`, 2,473 test users, 1,000 Unseen Fold-In)**:

| Training Regime & Serving Pipeline | Hit@20 | Recall@20 | NDCG@20 | Unseen N@20 | Post23 Rec@20 | `≥26-06` NewH@20 | NicheR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Fresh2026_Decay3y` — `Pareto_B500` (Self-Maintained) | **0.5896** | 0.1058 | **0.0941** | **0.1008** | **0.1123** | **0.2525** | 0.0350 |
| `Mixed2026_Decay2y` — `Pareto_B500` (Historical Reference) | 0.5863 | **0.1062** | 0.0938 | 0.1007 | 0.1093 | 0.2507 | **0.0471** |

Full reports and raw JSON evidence are preserved under [`research/reports/`](research/reports/) and [`research/results/`](research/results/).

---

## Repository Layout

```text
fanji-recommendation/
├── fanji_rec/                 # Production & training Python package
│   ├── catalog.py             # EmbeddingGemma 256D catalog loader & search index
│   ├── core23.py              # Pure-NumPy Core 2.3 semantic baseline
│   ├── pack.py                # Core30ModelPack v2 (subject_id-keyed, async bridge, 6 algos, explanations)
│   ├── pipeline.py            # Anonymization, reconciliation tombstones, versioned snapshots
│   ├── collector.py           # Pure-stdlib overseas Bangumi v0 incremental & reconciliation collector
│   ├── train.py               # Formal GPU training + validation gate + registry CLI
│   ├── models/trainers.py     # GPU/CPU EDLAE, ALS++, Mult-VAE++ (training-only)
│   └── serving/               # CPU HTTP inference server, overseas proxy, hot-reload & rollback CLI
├── web/                       # Public Web Recommendation Lab (deployed to GitHub Pages)
├── configs/                   # Frozen config, model_registry.json, dataset_registry.json, env snapshot
├── deploy/                    # Sanitized systemd units, timers & nginx templates (no IPs/secrets)
├── docs/                      # ALGORITHMS.md, DATA_AND_LICENSING.md, OPERATIONS.md
├── research/                  # Complete preserved Phase 1/2/3 reports, scripts & JSON/MD evidence
├── tests/                     # Automated unit & HTTP API integration tests
├── LICENSE                    # Apache License 2.0
├── NOTICE                     # Third-party data, model & algorithmic attributions
└── CITATION.cff               # Academic citation metadata
```

---

## Quickstart

### 1. Run Pure-CPU Serving Locally (Zero PyTorch)

```bash
pip install -r requirements-serving.txt

# Download the public EmbeddingGemma 256D anime snapshot
python -c "from pathlib import Path; from fanji_rec.catalog import Catalog; Catalog.download_public_snapshot(Path('_work/snapshot'))"

# Download `core30-v3.0.0-fresh202612` from GitHub Releases into `_work/state/models/core30-v3.0.0-fresh202612`
# Activate & verify SHA-256:
python -m fanji_rec.serving.ctl --state-dir _work/state --catalog-dir _work/snapshot activate core30-v3.0.0-fresh202612

# Start the CPU inference server
python -m fanji_rec.serving.server --host 127.0.0.1 --port 8088 --catalog-dir _work/snapshot --state-dir _work/state
```

Then open `web/index.html?api=http://127.0.0.1:8088` via any static file server (e.g., `python -m http.server 8000 -d web`).

### 2. Retrain on Local GPU (RTX 5070)

```bash
pip install -e ".[train]"
python -m fanji_rec.train \
  --snapshot-dir _work/snapshot \
  --shards-dir _work/fresh_v0/shards \
  --dataset-version fanji-fresh-202612-full \
  --model-version core30-v3.0.0-fresh202612 \
  --out-dir _work/models/core30-v3.0.0-fresh202612 \
  --snapshot-out-dir _work/snapshots/fanji-fresh-202612-full \
  --registry-dir configs
```

### 3. Run Test Suite

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

---

## Documentation & Research Archive

- [Algorithm Specification & Formulas (`docs/ALGORITHMS.md`)](docs/ALGORITHMS.md)
- [Data Boundaries, Privacy & Third-Party Licenses (`docs/DATA_AND_LICENSING.md`)](docs/DATA_AND_LICENSING.md)
- [Long-Term Operations & Retraining Runbook (`docs/OPERATIONS.md`)](docs/OPERATIONS.md)
- [Research Baseline Freeze (`research/reports/BASELINE_FREEZE.md`)](research/reports/BASELINE_FREEZE.md)
- [Phase 2 Deep Optimization & Fresh Dataset Report (`research/reports/REPORT_PHASE2.md`)](research/reports/REPORT_PHASE2.md)
- [Phase 1 Baseline & Audit Report (`research/reports/REPORT.md`)](research/reports/REPORT.md)

## License & Citation

Code and official self-maintained model packs are licensed under the **Apache License 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)).
For academic use, please cite via [`CITATION.cff`](CITATION.cff).
