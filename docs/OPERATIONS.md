# Long-Term Operations, Retraining & Asset Management Guide

Fanji Recommendation Core 3.0 operates on a **Local GPU Training + Autonomous Server Maintenance + Pure-CPU Serving** lifecycle. Even when the local RTX 5070 workstation is powered off for weeks or months, the servers continue tracking new anime, maintaining fresh public interaction shards, and serving live recommendations.

---

## 1. Autonomous Server Cadence (Zero Local Dependency)

### Overseas Node (`falanke`)
- **`fanji-rec-bgm-proxy.service`**: Loopback-only (`127.0.0.1:8448`) authenticated fixed-route Bangumi v0 public collection fetcher for the live Web Lab (`MemoryMax=256M`, `CPUQuota=40%`).
- **`fanji-rec-collector-incremental.timer`** (Weekly, Sunday 03:00 CST):
  1. Syncs the latest non-NSFW anime whitelist from `https://snapshot.junmeng.work/recommend/v1/manifest`.
  2. Runs `fetch --incremental --refresh-age-days 7 --max-users 4000 --max-pages 4 --rate 4.0`.
  3. Runs `audit-boundary` and updates anonymous `/var/lib/fanji-rec-collector/status.json`.
- **`fanji-rec-collector-reconcile.timer`** (Weekly, Wednesday 04:00 CST):
  1. Runs rolling 60-day full reconciliation `reconcile --reconcile-age-days 60 --max-users 2500 --max-pages 4 --rate 4.0`.
  2. Runs `audit-boundary` and refreshes anonymous `status.json`.

### Domestic Serving Node (`sim-cloud`)
- **Existing Archive + EmbeddingGemma pipeline** (`bangumi-archive.timer` + `bangumi-recommendation-worker.service`): Automatically updates `/srv/bangumi-recommendation/v1` every Wednesday with newly aired anime and 256D semantic vectors.
- **`fanji-rec-tunnel.service`**: Dedicated restricted SSH port forward (`127.0.0.1:8089 -> falanke:127.0.0.1:8448`).
- **`fanji-rec-core.service`**: Pure NumPy/SciPy CPU serving API (`127.0.0.1:8088`, `MemoryHigh=700M`, `MemoryMax=900M`, `CPUQuota=100%`, `OPENBLAS_NUM_THREADS=1`).
  - Automatically checks `/srv/bangumi-recommendation/v1/manifest` and `/var/lib/fanji-rec-core/current` every 60 seconds (or immediately on `systemctl reload fanji-rec-core` via `SIGHUP`).
  - When Archive adds new anime, `core30-fp16-v2` hot-rebinds all `subject_id`s and projects new anime through the 3 zero-shot EmbeddingGemma bridges with zero downtime.

---

## App integration on the existing serving instance

- `POST /recommend/v3/recommend` accepts `collections` and `algorithm: "pareto"`. Direct callers may opt into cold start
  with `allowColdStart: true`, including when all supplied items are outside the non-NSFW catalog. Older clients receive the
  existing 422 for an empty history. Pareto orders and explanations use the same engine path as Web Lab's `/compare`.
- Only work ID, collection status, rating and an optional timestamp are consumed for direct collections. Fanji rounds known
  preference times to whole days and excludes private entries. The body is not written back to the collection proxy,
  collector, training data, feedback database or access log. Core inference shares the bounded inference pool with hybrid
  similarity. Model and catalog versions come from the one engine snapshot held for each request.
- App cards include bounded Archive tags, staff, episode count and series facts. `GET /recommend/v3/catalog/continuations`
  publishes the same non-NSFW graph to every caller, without any history in the request. Predecessors must be known and
  non-NSFW. The server caches the serialized and compressed graph per catalog version. The app checks completion and
  exclusions on-device.
- Activate a verified application artifact on the existing `fanji-rec-core` service with the matching nginx include.
  The catalog, model pack and rollback links remain reusable. Existing Lab routes and the separate legacy recall endpoints
  remain compatible. Verify the cold route, continuations, and the matching Pareto result before shipping the app.

## 2. Periodic Retraining on Local RTX 5070 (Recommended Monthly / Quarterly)

1. **Pull audited anonymous shards ONLY** (never copy `collector_state.sqlite3` or `local_anon_salt.txt`):
   ```powershell
   scp falanke:/var/lib/fanji-rec-collector/shards/*.jsonl.gz _work/fresh_v0/shards/
   ```
2. **Refresh local EmbeddingGemma 256D catalog snapshot**:
   ```powershell
   python -c "from pathlib import Path; from fanji_rec.catalog import Catalog; Catalog.download_public_snapshot(Path('_work/snapshot'))"
   ```
3. **Train, verify quality gate & register new version**:
   ```powershell
   $ver = "core30-v3.0.1-fresh202701"
   $ds  = "fanji-fresh-202701-full"
   python -m fanji_rec.train `
     --snapshot-dir _work/snapshot `
     --shards-dir _work/fresh_v0/shards `
     --dataset-version $ds `
     --model-version $ver `
     --out-dir "_work/models/$ver" `
     --snapshot-out-dir "_work/snapshots/$ds" `
     --registry-dir configs
   ```
4. **Publish persistent cloud model asset to GitHub Releases**:
   ```powershell
   tar -czf "_work/$ver.tar.gz" -C _work/models $ver
   gh release create $ver "_work/$ver.tar.gz" "configs/pack_manifest_$ver.json" --title "Core 3.0 Model Pack $ver"
   ```
5. **Deploy & Hot-Reload on `sim-cloud`**:
   ```bash
   # Upload verified archive to /var/lib/fanji-rec-core/models/$ver
   sudo -u fanji-rec /opt/fanji-rec-core/venv/bin/python -m fanji_rec.serving.ctl \
     --state-dir /var/lib/fanji-rec-core \
     --catalog-dir /srv/bangumi-recommendation/v1 \
     activate "$ver"
   sudo systemctl reload fanji-rec-core
   ```

---

## 3. Instant Rollback & Monitoring

### Instant Atomic Rollback
```bash
sudo -u fanji-rec /opt/fanji-rec-core/venv/bin/python -m fanji_rec.serving.ctl \
  --state-dir /var/lib/fanji-rec-core \
  --catalog-dir /srv/bangumi-recommendation/v1 \
  rollback
sudo systemctl reload fanji-rec-core
```

### Live Monitoring Checks
```bash
curl -s https://snapshot.junmeng.work/recommend/v3/health
curl -s https://snapshot.junmeng.work/recommend/v3/status | python3 -m json.tool
systemctl status fanji-rec-core fanji-rec-tunnel
ssh falanke "systemctl status fanji-rec-bgm-proxy && systemctl list-timers fanji-rec-collector-*"
```
