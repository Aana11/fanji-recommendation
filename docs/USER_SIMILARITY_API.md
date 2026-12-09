# User Interest Similarity & Similar-User Retrieval API Contract

This document defines the unified HTTP and Python engine contract for user taste profiling, pairwise user similarity comparison, similar-user retrieval, incremental profile updates, model version management, and anonymous similarity evaluation feedback. Both the **Fanji HarmonyOS client** and the **public Web Recommendation Lab** consume the exact same pure-CPU engine (`fanji_rec.user_similarity.UserSimilarityEngine`).

---

## 1. Unified User Input Spec (`UserSpec`)

Any endpoint accepting a user (`userA`, `userB`, `queryUser`, or each entry of `candidates`) accepts **any** of the following input forms interchangeably — enabling seamless cross-source comparison (e.g., Bangumi rich history vs. Fanji local sparse IDs):

| Source Type | Payload Fields | Resulting `inputMode` |
|---|---|---|
| Prebuilt Profile | `{"profile": <UserTasteProfile>, "displayName": "..."}` | Preserves original mode; instant compare |
| Bangumi Public User | `{"username": "sai"}` | `rich_history` (fetched via proxy, zero persistence) |
| Curated Preset | `{"presetId": "scifi_thriller"}` | `rich_history` |
| Rich Collection List | `{"collections": [{"subjectId": 10380, "status": 2, "rating": 9, "updatedAt": 1700000000}, ...]}` | `rich_history` (supports up to `2,000` items; `private: true` & NSFW auto-filtered) |
| Sparse Subject IDs | `{"subjectIds": [10380, 37685, 324, ...]}` | `sparse_ids` (no rating/status/timestamp required) |

---

## 2. Supported Representation Modes (`mode`)

- `hybrid` *(research default)*: Centered adaptive 4-way fusion (`EmbeddingGemma 0.12 + EDLAE_IDF+Bridge 0.08 + Mult-VAE++ 0.25 + ALS++ 0.55`; automatically shifts up to `0.55` semantic weight when warm collaborative coverage drops below `50%`).
- `cf`: Centered 3-way collaborative fusion (`ALS++ 0.55 + Mult-VAE++ 0.33 + EDLAE 0.12`).
- `semantic`: Centered EmbeddingGemma 256D semantic profile + multi-cluster diagnostic.
- `als`: Centered ALS++ 128D bridged fold-in.
- `multvae`: Centered Mult-VAE++ 256D dual pos/neg encoder.
- `edlae`: Centered IDF-weighted EDLAE 192D + EmbeddingGemma zero-shot U-bridge.
- `legacy576`: Uncentered legacy 576D baseline (no Mult-VAE++, no calibration) for direct A/B reference.

---

## 3. HTTP Endpoints (`/recommend/v3/users/*`)

All endpoints enforce CORS allowlist, `Cache-Control: no-store` (for user-level POST routes), bounded concurrency (`503 INFERENCE_BUSY`), sliding-window rate limits, `256 KiB` body limit, and strict zero-PII logging (no usernames, IPs, or collection histories are persisted or logged).

### 3.1 `GET /recommend/v3/users/modes`
Returns supported similarity modes, active `modelVersion`, `catalogVectorVersion`, `profileAlgoVersion`, and `calibrationVersion`.

### 3.2 `POST /recommend/v3/users/profile`
Builds a versioned, serializable `UserTasteProfile`.

Request:
```json
{
  "collections": [{"subjectId": 10380, "status": 2, "rating": 10, "updatedAt": 1700000000}],
  "includeVectors": true,
  "includeIncrementalState": true,
  "compactFp16": true
}
```
Response includes `profile` with:
- Version header: `profileSchemaVersion`, `profileAlgoVersion`, `modelVersion`, `catalogVectorVersion`, `calibrationVersion`, `createdAtUtc`, `updatedAtUtc`
- `summary`: `inputMode`, `matchedAnimeCount`, `warmCoverage`, `activityTier`, `nicheScore`, `diversityScore`, `driftScore`, `tasteClusters`, `topTags`, `topCreators`, `effectiveWeights`, `anchorSubjects`
- `vectors`: compact `fp16_b64` (or `float32_list`) multi-space vectors (`fused`, `cf`, `semantic`, `edlae`, `multvae`, `als`, `legacy576`, `clusters`)
- `incrementalState`: compact per-item ledger (`items`) + linear sufficient accumulators (`edlaeRawSum`, `semLongSum`)

### 3.3 `POST /recommend/v3/users/profile/update`
Incrementally updates an existing serialized `profile` using `upsert`, `upsertSubjectIds`, and/or `removeSubjectIds`.

- Maintains exact numerical parity with a full rebuild across all 4 models.
- Automatically detects `modelVersion` or `catalogVectorVersion` drift and seamlessly rebuilds the profile against the active model pack using the carried ledger (`update.rebuiltForVersionUpgrade: true`).

### 3.4 `POST /recommend/v3/users/compare`
Compares `userA` and `userB` in any source combination (`rich_vs_rich`, `sparse_vs_sparse`, `rich_vs_sparse`).

Request:
```json
{
  "userA": {"presetId": "scifi_thriller"},
  "userB": {"subjectIds": [93044, 4019, 340, 1948, 842]},
  "mode": "hybrid",
  "includeExplanation": true,
  "feedbackSource": "web"
}
```
Response includes:
- Calibrated `score` (`0..100`), `rawCosine`, `matchProbability`, `percentile`, `confidence`, and `tier` (`soulmate / high / moderate / partial / divergent`)
- `channels`: calibrated & raw scores across all 7 modes + `semanticMultiClusterCosine` + `recentSemanticCosine`
- `explanation`: `summary`, `highlights`, `directOverlap`, `sharedFavorites` (IDF-salience ranked), `crossAnimeBridges` (zero-overlap latent bridges), `sharedTags`, `sharedCreators`, `ratingAgreement` (`mae`, `pearson`), `sharedDrops`, and `divergences` (`ratingClashes`, `uniqueToA`, `uniqueToB`)
- `similarityFeedbackToken`: HMAC-signed anonymous evaluation token (7-day expiry)

### 3.5 `POST /recommend/v3/users/similar`
Retrieves Top-K similar users for `queryUser` from a caller-supplied `candidates` list and/or built-in presets (`includePresets: true`).

Request:
```json
{
  "queryUser": {"username": "sai"},
  "candidates": [{"id": "friend_1", "subjectIds": [10380, 324, 37685]}],
  "includePresets": true,
  "excludeIds": [],
  "mode": "hybrid",
  "topK": 10,
  "includeExplanations": true,
  "feedbackSource": "client"
}
```

### 3.6 Anonymous Similarity Feedback (`POST /recommend/v3/feedback`)
Supports real-user evaluation of similarity judgments without storing any user identity or collections:

```json
{
  "kind": "similarity_vote",
  "similarityFeedbackToken": "<signed-token>",
  "vote": "very_accurate"
}
```
Valid votes: `very_accurate`, `accurate`, `overestimated`, `underestimated`, `inaccurate`. Aggregated anonymously under `GET /recommend/v3/feedback/stats` (`similarityBySource`, `similarityByPairMode`, `similarityByModel`, `totalSimilarityVotes`).
