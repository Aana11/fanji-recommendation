# User Interest Similarity & Similar-User Retrieval API Contract

This document defines the production HTTP and Python engine contract for user taste profiling, pairwise user similarity comparison, full-pool managed similar-user retrieval, incremental profile/index updates, model version compatibility, and anonymous evaluation feedback. Both the **Fanji HarmonyOS client / account service** and the **public Web Recommendation Lab** share the exact same pure-CPU engine (`fanji_rec.user_similarity.UserSimilarityEngine` + `ManagedUserIndex`).

---

## 1. Unified User Input Spec (`UserSpec`) & Full History Support

- **No 2,000-item truncation**: `normalize_user_records` ingests a user's **complete** non-NSFW collection across the entire anime catalog (up to `50,000` raw input rows DoS guard; `truncatedByInputCap: false` on all real users).
- **Compact & Gzip Payloads**: `/recommend/v3/users/*` supports up to **`2 MiB`** JSON request bodies AND `Content-Encoding: gzip` (decompressed cap `2 MiB`). `collections` accepts both dict objects and compact 4-element arrays `[subjectId, status, rating, updatedAt]`.

| Source Type | Payload Fields | Resulting `inputMode` |
|---|---|---|
| Prebuilt Profile | `{"profile": <UserTasteProfile>, "displayName": "..."}` | Preserves original mode |
| Bangumi Public User | `{"username": "sai"}` | `rich_history` (via proxy; zero persistence) |
| Curated Preset | `{"presetId": "scifi_thriller"}` | `rich_history` |
| Rich Collection List | `{"collections": [{"subjectId": 10380, "status": 2, "rating": 9, "updatedAt": 1700000000}]}` or `{"collections": [[10380, 2, 9, 1700000000]]}` | `rich_history` (`private: true` & NSFW filtered) |
| Sparse Subject IDs | `{"subjectIds": [10380, 37685, 324]}` | `sparse_ids` |

---

## 2. Score Semantics, Calibration Target, Confidence & Version Reliability

Every comparison and retrieval match explicitly separates **taste alignment** from **estimation reliability**:

| Field | Range | Exact Meaning |
|---|---|---|
| `rawCosine` | `[-1, 1]` | Unshrunk inner product of population-centered unit vectors (`0.0` ≈ random-pair median). |
| `shrinkageFactor` | `(0, 1]` | Empirical Bayes low-sample variance shrinkage $\sqrt{\min(n_A, n_B) / (\min(n_A, n_B) + 6)}$, preventing 1–5 item pairs from triggering false 95%+ matches. |
| `calibratedCosine` | `[-1, 1]` | `rawCosine * shrinkageFactor`, fed into logistic calibration and percentile estimation. |
| `matchProbability` / `score` | `[0, 1]` / `[0, 100]` | **Calibration Target**: Balanced 50/50 posterior probability $P(\text{same-taste equivalence} \mid s_{\text{eff}}) = \sigma(a \cdot s_{\text{eff}} + b)$ fitted on series-disjoint same-user splits vs random distinct-user pairs. **Not** direct anime overlap %. |
| `percentile` | `[0, 99.9]` | Empirical percentile against the random distinct-user pair distribution. |
| `confidence` | `[0.1, 1.0]` | Estimation stability derived from `min(nA, nB)`, warm collaborative coverage, input richness, and version match (**not** similarity magnitude). |
| `reliability` | `high \| medium \| low \| very_low` | Discrete guardrail tier (`very_low` for `<3` items, `low` for `<8` items or semantic version fallback, `medium` for `<20`, `high` for `≥20` & `confidence ≥ 0.72`). |
| `warnings` | `string[]` | Explicit flags: `VERY_LOW_SAMPLE_SIZE`, `LOW_SAMPLE_SIZE`, `LOW_WARM_COVERAGE`, `SPARSE_INPUT_MODE`, `CROSS_CATALOG_VERSION`, `MODEL_VERSION_MISMATCH_SEMANTIC_FALLBACK`. |

### Version Compatibility Guardrails
- **Same `modelVersion`, newer weekly `catalogVectorVersion`**: Compatible (`catalog_drifted_compatible`); EmbeddingGemma 256D vectors remain aligned.
- **Different `modelVersion` (collaborative model retrain)**: Collaborative spaces (`EDLAE`, `Mult-VAE++`, `ALS++`) are only identifiable up to orthogonal rotation across retrains (measured cross-version median cosine `≈ 0.00`, whereas EmbeddingGemma semantic remains `+0.975`).
  - Profiles carrying `incrementalState.items` (or stored in `ManagedUserIndex`) are **automatically rebuilt** into the active model space (`autoRebuilt: true`).
  - Vector-only profiles without a ledger return **HTTP `409 PROFILE_VERSION_MISMATCH`** by default (preventing silent bogus scores), unless the caller explicitly sets `allowSemanticFallbackOnVersionMismatch: true` (explicitly falling back to `semantic` mode with warning).

---

## 3. Public Endpoints (`/recommend/v3/users/*`, Exposed via Nginx)

- `GET /recommend/v3/users/modes` — List supported modes (`hybrid / cf / semantic / als / multvae / edlae / legacy576`) and active model/calibration versions.
- `GET /recommend/v3/users/index/status` — Public aggregate index summary (full per-namespace telemetry returned to internal/admin callers).
- `POST /recommend/v3/users/profile` — Build a versioned, serializable `UserTasteProfile` (`includeVectors`, `includeIncrementalState`, `compactFp16`).
- `POST /recommend/v3/users/profile/update` — Incrementally update a serialized profile (`upsert`, `upsertSubjectIds`, `removeSubjectIds`) with exact full-rebuild parity and automatic version upgrade.
- `POST /recommend/v3/users/compare` — Pairwise comparison across any mix of sources, returning calibrated score, all 7 channels, `reliability`, `warnings`, `scoreSemantics`, rich explanations, and `similarityFeedbackToken`.
- `POST /recommend/v3/users/similar` — Top-K similar-user retrieval over pre-warmed persistent `"presets"` namespace (zero per-request rebuild!), optional internal `indexNamespace`, and/or up to `256` ad-hoc `candidates`.
- `POST /recommend/v3/feedback` (`kind: "similarity_vote"`) — Anonymous HMAC-signed 5-tier accuracy evaluation (`very_accurate`, `accurate`, `overestimated`, `underestimated`, `inaccurate`).

---

## 4. Persistent Full-Pool Managed Index API (For Fanji Account Service Integration)

Backed by SQLite WAL (`state_dir/user_index.sqlite3`, zlib-compressed profiles) + contiguous `float32` geometric-growth RAM matrices per `namespace` with **O(1) incremental upsert & swap-remove** (zero per-request index rebuild, no 64-candidate cap, `< 2.5 ms` exact retrieval at 20,000 users).

**Access Boundary**: Never routed through public Nginx. Requires either direct unproxied loopback (`127.0.0.1:8088`, no `X-Real-IP`/`X-Forwarded-For`) or valid `X-Fanji-Index-Key` when `--index-admin-key-file` is configured; external requests receive `403 INDEX_ADMIN_REQUIRED`.

| Endpoint | Purpose |
|---|---|
| `POST /recommend/v3/users/index/upsert` | Upsert a single Fanji user into `namespace` (e.g. `"fanji"`) from full `collections`/`subjectIds`/`profile` **or** apply incremental deltas (`upsert`, `upsertSubjectIds`, `removeSubjectIds`) directly against the indexed user. |
| `POST /recommend/v3/users/index/batch` | Atomically batch-upsert up to `1,000` users (and optional `removeUserIds`) in one SQLite transaction + contiguous RAM update. |
| `POST /recommend/v3/users/index/delete` | Remove user(s) by `userIds` in O(1) RAM swap-remove + SQLite delete. |
| `POST /recommend/v3/users/index/rebuild` | Re-encode stale indexed profiles after a model pack or catalog update (also runs automatically on `EngineRuntime.reload()` for collaborative model upgrades). |
| `POST /recommend/v3/users/similar` | Query full `indexNamespace` directly via `queryUserId` (zero re-encoding!) or `queryUser`, with `topK` (up to `100`), `minMatchedCount`, `excludeIds`, and `mode`. |
