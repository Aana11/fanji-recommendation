# Data Governance, Privacy Isolation & Third-Party Licensing

## 1. Strict Zone Separation

To protect user privacy and keep the open-source repository 100% free of personal data or secrets, the system enforces a hard physical and mechanical separation between three zones:

| Zone | Location | Contents | Public / Git Boundary |
|---|---|---|---|
| **Collector Zone** | Private server `/var/lib/fanji-rec-collector/` (`chmod 700`) | `collector_state.sqlite3` (scheduling cursors), `local_anon_salt.txt` (`chmod 600`) | **NEVER** committed, exported, or copied to inference nodes |
| **Anonymous Training Zone** | Private shards synced to local RTX 5070 (`_work/`, gitignored) | `shards/*.jsonl.gz` & `*.parquet` strictly restricted to 5 columns: `(anon_user_hash, subject_id, status, rating, updated_at)` | Zero usernames, zero comments, zero NSFW; verified by `audit-boundary` before training |
| **Public Open-Source & Serving Zone** | GitHub repo, GitHub Releases, CPU serving node | Source code, research reports, immutable `core30-fp16-v2` aggregate model weights, SHA-256 manifests, anonymous evaluation aggregates | Apache 2.0; zero raw user interactions |

## 2. Mechanical Boundary Audit

Before any formal training run, `python -m fanji_rec.collector --data-dir <dir> audit-boundary` verifies:
- `schema_violations == 0` (exact 5-column whitelist)
- `bad_hash_format_count == 0` (16-char lowercase hex salted SHA-256)
- `raw_user_key_leak_count == 0` (no raw username/UID appears anywhere in shards)
- `nsfw_or_unmapped_rows == 0` (strictly filtered against EmbeddingGemma non-NSFW catalog)
- `bad_status_rows == 0` and `bad_rating_rows == 0`

## 3. Window-Safe Periodic Reconciliation

Weekly incremental fetches use Bangumi v0 `updated_at DESC` early-stopping (`seen_max_ts`), which is fast (~50 min for 20k users) but cannot observe deleted collections. To resolve this without re-scraping the entire user pool every week:
- A weekly rolling reconciliation timer (`reconcile --reconcile-age-days 60 --max-users 2500 --max-pages 4`) refreshes ~1/9th of valid users with `seen_max_ts = 0`, completing a full cycle every ~60 days.
- `apply_reconciliation_tombstones()` purges deleted entries for users under the page cap (`< 350` items), while for capped heavy users it purges ONLY missing items whose `updated_at >= min_reconciled_ts` — preventing false deletion of older pre-window history.

## 4. Public Web Lab Privacy Controls

- When a visitor enters a Bangumi username/UID in the Web Recommendation Lab, the overseas proxy fetches public anime collections in RAM (3-minute bounded LRU cache, max 64 profiles and 20,000 collection rows, zero disk writes).
- Both Nginx and the Python serving daemon disable access logging on inference endpoints and strip `Cookie`, `Authorization`, `X-Forwarded-For`, and `X-Real-IP`.
- Explicit anonymous assessments record the recommended work ID, the model version and algorithm that produced the card, the source (app or web), the selected rating, and timestamps. An independent random ID per rendered recommendation lets the same card show and replace its vote for seven days. The evaluation database stores no account, installation or browser ID, IP address, or collection history.
- For app mixed recommendations, first visibility of at least half a card on the feedback screen is counted once per signed card. Evaluation stores UTC day, arm, policy, selection probability, scores, server and displayed ranks, tail/release flags and whether anonymous actions are enabled. No user-level grouping key is issued.
- On supported app versions anonymous actions default on for local non-guest profiles, independently of collection personalization. Turn them off in recommendation filters to clear local attribution. Only recent visible cards are eligible (up to seven days, last 100 records). The app reports the signed card token and action, never the collection row, history, profile, comment, rating, progress, or client clock. The database retains a detail-open bit and the latest wish, watching, completed or dropped state. Undo, pause and privatization remove a previous public conversion. Private and sensitive states never enter research. Disabling stops new reports, without erasing prior anonymous counts. Web Lab does not emit these app actions.
- The restricted weekly JSON contains aggregate counts and rates only. Explicit and implicit measures are separate. See [weekly protocol](DISCOVERY.md).
- A private collection never becomes app inference or feedback input. The app compares cards against the full local collection. Web input obtained through Bangumi's public proxy excludes private records. Blind comparisons are kept in a separate table. Legacy Web card votes have different semantics and remain outside the new counts.

## 5. Third-Party Data & Model License Matrix

| Asset | Source & License | Redistribution Status |
|---|---|---|
| Engine code (`fanji_rec/`, `web/`, `research/src/`) | Original clean-room code (Apache 2.0) | Open-sourced in `Aana11/fanji-recommendation` |
| Official Core 3.0 Model Pack (`core30-v3.0.0-fresh202612`) | Trained exclusively on self-maintained anonymized Bangumi v0 public aggregates | Published on GitHub Releases (Apache 2.0, irreversible aggregate matrices only) |
| Bangumi Archive metadata & relation graph | `bangumi/Archive` (CC0 / public data) | Consumed dynamically via public manifest; not duplicated in git |
| `google/embeddinggemma-300m` | Gemma Terms of Use | Weights are **NOT** redistributed; users load public vectors or run Gemma externally |
| Kaggle `bangumi15M` (2008–2023 historical baseline) | Unspecified redistribution license | **Excluded** from repo and public model releases; cited strictly as offline historical research benchmark |
