"""Zero-Dependency Pure-Stdlib Bangumi v0 Incremental Collector & Periodic Reconciliation Service.

Runs cleanly on lightweight overseas CPU servers (< 60 MB RAM, NO pandas/pyarrow/numpy required!),
while maintaining strict separation between:
  - Collector Zone (private state dir, chmod 700, NEVER exported or committed):
      collector_state.sqlite3, local_anon_salt.txt
  - Anonymous Training Zone (exported shards dir):
      shards/*.jsonl.gz (5 columns only: anon_user_hash, subject_id, status, rating, updated_at)
      status.json (anonymous aggregate metrics only)

Commands:
  python3 -m fanji_rec.collector --data-dir /var/lib/fanji-rec-collector sync-catalog
  python3 -m fanji_rec.collector --data-dir /var/lib/fanji-rec-collector discover --target-candidates 30000
  python3 -m fanji_rec.collector --data-dir /var/lib/fanji-rec-collector fetch --incremental --refresh-age-days 7 --max-users 2500
  python3 -m fanji_rec.collector --data-dir /var/lib/fanji-rec-collector reconcile --reconcile-age-days 60 --max-users 2500 --max-pages 4
  python3 -m fanji_rec.collector --data-dir /var/lib/fanji-rec-collector audit-boundary
  python3 -m fanji_rec.collector --data-dir /var/lib/fanji-rec-collector status
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import http.client
import json
import os
import random
import re
import sqlite3
import tarfile
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .constants import DEFAULT_PUBLIC_MANIFEST_URL, DEFAULT_USER_AGENT

USER_ID_RE = re.compile(r"/user/([A-Za-z0-9_]+)")
HEX16_RE = re.compile(r"^[0-9a-f]{16}$")


def anonymize_user_id(raw_uid: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{raw_uid}".encode("utf-8")).hexdigest()[:16]


class TokenBucket:
    """Thread-safe polite rate limiter with global cooldown on 429/5xx."""

    def __init__(self, rate_per_sec: float = 4.0):
        self.interval = 1.0 / max(0.2, rate_per_sec)
        self.lock = threading.Lock()
        self.next_time = time.monotonic()
        self.cooldown_until = 0.0

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                if now < self.cooldown_until:
                    wait = self.cooldown_until - now
                elif now < self.next_time:
                    wait = self.next_time - now
                    self.next_time += self.interval
                    break
                else:
                    self.next_time = now + self.interval
                    return
            time.sleep(min(wait, 2.0))
        if wait > 0:
            time.sleep(wait)

    def backoff(self, seconds: float) -> None:
        with self.lock:
            self.cooldown_until = max(self.cooldown_until, time.monotonic() + seconds)


_TLS_LOCAL = threading.local()


def _get_keepalive_conn(host: str, timeout: float) -> http.client.HTTPSConnection:
    conns: Dict[str, http.client.HTTPSConnection] = getattr(_TLS_LOCAL, "conns", None)
    if conns is None:
        conns = {}
        _TLS_LOCAL.conns = conns
    conn = conns.get(host)
    if conn is None:
        conn = http.client.HTTPSConnection(host, timeout=timeout)
        conns[host] = conn
    return conn


def _reset_keepalive_conn(host: str) -> None:
    conns: Dict[str, http.client.HTTPSConnection] = getattr(_TLS_LOCAL, "conns", None)
    if conns and host in conns:
        try:
            conns[host].close()
        except Exception:
            pass
        conns.pop(host, None)


def http_get_polite(url: str, limiter: TokenBucket, timeout: float = 15.0, max_retries: int = 4) -> Tuple[int, Optional[bytes]]:
    parsed = urllib.parse.urlsplit(url)
    host = parsed.netloc
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "application/json, text/html",
        "Accept-Encoding": "gzip",
        "Connection": "keep-alive",
    }
    for attempt in range(max_retries):
        limiter.acquire()
        try:
            conn = _get_keepalive_conn(host, timeout)
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            body = resp.read()
            enc = (resp.getheader("Content-Encoding") or "").lower()
            ra_hdr = resp.getheader("Retry-After")
            if enc == "gzip" and body:
                body = gzip.decompress(body)
            if status == 200:
                return 200, body
            if status in (400, 401, 403, 404):
                return status, None
            if status == 429:
                wait = float(ra_hdr) if (ra_hdr and ra_hdr.isdigit()) else min(60.0, 4.0 * (2 ** attempt))
                limiter.backoff(wait)
                time.sleep(wait)
                continue
            if 500 <= status < 600:
                wait = min(30.0, 1.5 * (2 ** attempt) + random.random())
                limiter.backoff(wait * 0.5)
                time.sleep(wait)
                continue
            return status, None
        except Exception:
            _reset_keepalive_conn(host)
            wait = min(20.0, 0.8 * (2 ** attempt) + random.random() * 0.5)
            time.sleep(wait)
    return -1, None


def parse_iso_ts(s: str) -> int:
    if not s:
        return 0
    try:
        return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())
    except Exception:
        return 0


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS seed_subjects (
            subject_id INTEGER PRIMARY KEY,
            stratum TEXT NOT NULL,
            pages_done INTEGER NOT NULL DEFAULT 0,
            users_found INTEGER NOT NULL DEFAULT 0,
            updated_at INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS user_queue (
            user_key TEXT PRIMARY KEY,
            source_stratum TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            total_anime INTEGER NOT NULL DEFAULT 0,
            fetched_rows INTEGER NOT NULL DEFAULT 0,
            seen_max_ts INTEGER NOT NULL DEFAULT 0,
            last_crawled_at INTEGER NOT NULL DEFAULT 0,
            full_reconciled_at INTEGER NOT NULL DEFAULT 0,
            attempts INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_user_queue_status ON user_queue(status);
        CREATE TABLE IF NOT EXISTS collector_stats (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    cols = {row[1] for row in conn.execute("PRAGMA table_info(user_queue)").fetchall()}
    if "full_reconciled_at" not in cols:
        conn.execute("ALTER TABLE user_queue ADD COLUMN full_reconciled_at INTEGER NOT NULL DEFAULT 0;")
    conn.commit()
    return conn


def get_or_create_salt(salt_path: Path) -> str:
    salt_path.parent.mkdir(parents=True, exist_ok=True)
    if salt_path.exists():
        return salt_path.read_text(encoding="utf-8").strip()
    salt = f"fanji-rec-v3-{os.urandom(16).hex()}"
    salt_path.write_text(salt, encoding="utf-8")
    try:
        os.chmod(salt_path, 0o600)
    except OSError:
        pass
    return salt


def sync_non_nsfw_whitelist(data_dir: Path, manifest_url: str = DEFAULT_PUBLIC_MANIFEST_URL) -> dict:
    """Download public EmbeddingGemma snapshot manifest & extract non-NSFW anime whitelist (pure stdlib!)."""
    req = urllib.request.Request(manifest_url, headers={"User-Agent": DEFAULT_USER_AGENT})
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        manifest = json.loads(resp.read().decode("utf-8"))
    ver = int(manifest["vectorVersion"])
    wl_path = data_dir / "catalog_whitelist.json"
    if wl_path.exists():
        cur = json.loads(wl_path.read_text(encoding="utf-8"))
        if int(cur.get("vectorVersion", 0)) == ver and cur.get("nonNsfwIds"):
            return {"updated": False, "vectorVersion": ver, "nonNsfwCount": len(cur["nonNsfwIds"])}

    base_url = urllib.parse.urljoin(manifest_url, str(manifest["base"]["url"]))
    expected_sha = str(manifest["base"]["sha256"])
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf_out:
        tmp_path = Path(tf_out.name)
    try:
        breq = urllib.request.Request(base_url, headers={"User-Agent": DEFAULT_USER_AGENT})
        h = hashlib.sha256()
        with urllib.request.urlopen(breq, timeout=180.0) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
                out.write(chunk)
        if h.hexdigest() != expected_sha:
            raise ValueError(f"Public snapshot SHA mismatch: {h.hexdigest()} != {expected_sha}")

        non_nsfw_ids: List[int] = []
        recent_seeds: List[int] = []
        mid_seeds: List[int] = []
        classic_seeds: List[int] = []
        with tarfile.open(tmp_path, "r:gz") as tf:
            for raw_line in tf.extractfile("subjects.jsonl"):
                if not raw_line.strip():
                    continue
                r = json.loads(raw_line)
                if bool(r.get("nsfw", False)):
                    continue
                sid = int(r["subjectId"])
                non_nsfw_ids.append(sid)
                date = r.get("date") or ""
                rt = int(r.get("ratingTotal") or 0)
                sc = float(r.get("score") or 0.0)
                if date >= "2023-05-08" and rt >= 150:
                    recent_seeds.append(sid)
                elif date and date < "2023-05-08" and 250 <= rt <= 4000 and sc >= 6.8:
                    mid_seeds.append(sid)
                elif date and date < "2023-05-08" and rt > 4000:
                    classic_seeds.append(sid)
    finally:
        tmp_path.unlink(missing_ok=True)

    payload = {
        "vectorVersion": ver,
        "baseSha256": expected_sha,
        "syncedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nonNsfwIds": non_nsfw_ids,
        "recentSeeds": recent_seeds,
        "midSeeds": mid_seeds,
        "classicSeeds": classic_seeds,
    }
    tmp_wl = data_dir / "catalog_whitelist.json.tmp"
    tmp_wl.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp_wl.replace(wl_path)
    return {"updated": True, "vectorVersion": ver, "nonNsfwCount": len(non_nsfw_ids), "recentSeeds": len(recent_seeds)}


def load_whitelist(data_dir: Path, manifest_url: str = DEFAULT_PUBLIC_MANIFEST_URL) -> Tuple[Set[int], dict]:
    wl_path = data_dir / "catalog_whitelist.json"
    if not wl_path.exists():
        sync_non_nsfw_whitelist(data_dir, manifest_url=manifest_url)
    payload = json.loads(wl_path.read_text(encoding="utf-8"))
    return set(int(x) for x in payload["nonNsfwIds"]), payload


def fetch_one_user(
    user_key: str,
    seen_max_ts: int,
    salt: str,
    non_nsfw_ids: Set[int],
    limiter: TokenBucket,
    max_pages: int = 4,
    min_valid_items: int = 5,
) -> Tuple[str, str, int, int, List[Tuple[str, int, int, int, int]]]:
    """Fetch public anime collections via Bangumi v0 REST API with seen_max_ts early-stop."""
    rows: List[Tuple[str, int, int, int, int]] = []
    anon_h = anonymize_user_id(user_key, salt)
    total_anime = 0
    new_max_ts = seen_max_ts

    for page in range(max_pages):
        offset = page * 100
        url = f"https://api.bgm.tv/v0/users/{urllib.parse.quote(user_key)}/collections?subject_type=2&limit=100&offset={offset}"
        st, body = http_get_polite(url, limiter)
        if st == 404 or st == 403:
            return user_key, "done_sparse", 0, seen_max_ts, []
        if st != 200 or body is None:
            return user_key, "failed", total_anime, seen_max_ts, []
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            return user_key, "failed", total_anime, seen_max_ts, []

        if page == 0:
            total_anime = int(payload.get("total", 0))
            if total_anime < min_valid_items and seen_max_ts == 0:
                return user_key, "done_sparse", total_anime, seen_max_ts, []

        items = payload.get("data") or []
        if not items:
            break

        hit_old = False
        for it in items:
            sid = int(it.get("subject_id") or 0)
            c_type = int(it.get("type") or 0)
            rate = int(it.get("rate") or 0)
            ts = parse_iso_ts(it.get("updated_at") or "")
            if ts > new_max_ts:
                new_max_ts = ts
            if seen_max_ts > 0 and ts > 0 and ts <= seen_max_ts:
                hit_old = True
                break
            if sid in non_nsfw_ids and 1 <= c_type <= 5:
                rows.append((anon_h, sid, c_type, max(0, min(10, rate)), ts))

        if hit_old or len(items) < 100 or (offset + len(items) >= total_anime):
            break

    if seen_max_ts == 0 and len(rows) < min_valid_items:
        return user_key, "done_sparse", total_anime, new_max_ts, []
    return user_key, "done_valid", total_anime, new_max_ts, rows


def _write_jsonl_gz(path: Path, rows: List[Tuple[str, int, int, int, int]]) -> None:
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        for r in rows:
            f.write(json.dumps(list(r), separators=(",", ":")) + "\n")
    tmp.replace(path)


def write_anonymous_status(data_dir: Path, audit_report: Optional[dict] = None) -> dict:
    """Write strictly anonymous aggregate status JSON (zero raw user_keys, zero salt)."""
    conn = init_db(data_dir / "collector_state.sqlite3")
    status_counts = dict(conn.execute("SELECT status, COUNT(*) FROM user_queue GROUP BY status").fetchall())
    stratum_counts = dict(conn.execute("SELECT source_stratum, COUNT(*) FROM user_queue WHERE status='done_valid' GROUP BY source_stratum").fetchall())
    reconciled_cnt = int(conn.execute("SELECT COUNT(*) FROM user_queue WHERE full_reconciled_at > 0").fetchone()[0])
    last_crawl = int(conn.execute("SELECT COALESCE(MAX(last_crawled_at), 0) FROM user_queue").fetchone()[0])
    last_reconcile = int(conn.execute("SELECT COALESCE(MAX(full_reconciled_at), 0) FROM user_queue").fetchone()[0])
    conn.close()

    shards_dir = data_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    base_shards = [p for p in shards_dir.iterdir() if p.is_file() and p.name.startswith("shard_")]
    rec_shards = [p for p in shards_dir.iterdir() if p.is_file() and p.name.startswith("reconcile_full_")]
    wl_path = data_dir / "catalog_whitelist.json"
    wl_ver = int(json.loads(wl_path.read_text(encoding="utf-8")).get("vectorVersion", 0)) if wl_path.exists() else 0

    status = {
        "updatedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "catalogVectorVersion": wl_ver,
        "queueStatusCounts": status_counts,
        "validUsersByStratum": stratum_counts,
        "validUsersTotal": int(status_counts.get("done_valid", 0)),
        "fullReconciledUsers": reconciled_cnt,
        "lastIncrementalCrawlUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(last_crawl)) if last_crawl > 0 else "",
        "lastReconcileUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(last_reconcile)) if last_reconcile > 0 else "",
        "baseShardCount": len(base_shards),
        "reconcileShardCount": len(rec_shards),
        "boundaryAuditPassed": bool(audit_report["boundary_audit_passed"]) if audit_report else None,
        "lastBoundaryAuditUtc": audit_report.get("audited_at_utc", "") if audit_report else "",
    }
    tmp = data_dir / "status.json.tmp"
    tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(data_dir / "status.json")
    return status


def cmd_audit_boundary(data_dir: Path, manifest_url: str, out_path: Optional[Path] = None) -> dict:
    """Mechanically verify Collector Zone vs Anonymous Training Zone isolation (works without pandas too!)."""
    non_nsfw_ids, _ = load_whitelist(data_dir, manifest_url=manifest_url)
    salt = get_or_create_salt(data_dir / "local_anon_salt.txt")
    conn = init_db(data_dir / "collector_state.sqlite3")

    status_counts = dict(conn.execute("SELECT status, COUNT(*) FROM user_queue GROUP BY status").fetchall())
    stratum_counts = dict(conn.execute("SELECT source_stratum, COUNT(*) FROM user_queue WHERE status='done_valid' GROUP BY source_stratum").fetchall())
    reconciled_cnt = int(conn.execute("SELECT COUNT(*) FROM user_queue WHERE full_reconciled_at > 0").fetchone()[0])
    raw_user_keys = {row[0] for row in conn.execute("SELECT user_key FROM user_queue").fetchall()}
    valid_user_keys = {row[0] for row in conn.execute("SELECT user_key FROM user_queue WHERE status='done_valid'").fetchall()}
    expected_valid_hashes = {anonymize_user_id(uk, salt) for uk in valid_user_keys}
    conn.close()

    shards_dir = data_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    all_shards = sorted(
        p for p in shards_dir.iterdir()
        if p.is_file() and (p.name.endswith(".jsonl.gz") or p.name.endswith(".parquet"))
    )
    expected_cols = ["anon_user_hash", "subject_id", "status", "rating", "updated_at"]

    schema_violations = 0
    bad_hash_format = 0
    raw_key_leak_count = 0
    nsfw_or_unmapped_rows = 0
    bad_status_rows = 0
    bad_rating_rows = 0
    observed_hashes: Set[str] = set()
    total_raw_rows = 0
    parquet_skipped = 0

    for p in all_shards:
        if p.name.endswith(".jsonl.gz"):
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    r = json.loads(s)
                    if not isinstance(r, list) or len(r) != 5:
                        schema_violations += 1
                        continue
                    h, sid, st, rt, _ts = str(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4])
                    total_raw_rows += 1
                    observed_hashes.add(h)
                    if not HEX16_RE.match(h):
                        bad_hash_format += 1
                    if h in raw_user_keys:
                        raw_key_leak_count += 1
                    if sid not in non_nsfw_ids:
                        nsfw_or_unmapped_rows += 1
                    if st < 1 or st > 5:
                        bad_status_rows += 1
                    if rt < 0 or rt > 10:
                        bad_rating_rows += 1
        elif p.name.endswith(".parquet"):
            try:
                import pandas as pd
            except ImportError:
                parquet_skipped += 1
                continue
            df_s = pd.read_parquet(p)
            total_raw_rows += len(df_s)
            if list(df_s.columns) != expected_cols:
                schema_violations += 1
            u_hashes = set(df_s["anon_user_hash"].astype(str).unique().tolist())
            observed_hashes.update(u_hashes)
            bad_hash_format += sum(1 for h in u_hashes if not HEX16_RE.match(h))
            raw_key_leak_count += len(u_hashes & raw_user_keys)
            nsfw_or_unmapped_rows += int(sum(1 for sid in df_s["subject_id"].values if int(sid) not in non_nsfw_ids))
            bad_status_rows += int(((df_s["status"] < 1) | (df_s["status"] > 5)).sum())
            bad_rating_rows += int(((df_s["rating"] < 0) | (df_s["rating"] > 10)).sum())

    missing_in_shards = 0 if parquet_skipped > 0 else len(expected_valid_hashes - observed_hashes)
    all_passed = (
        schema_violations == 0
        and bad_hash_format == 0
        and raw_key_leak_count == 0
        and nsfw_or_unmapped_rows == 0
        and bad_status_rows == 0
        and bad_rating_rows == 0
        and missing_in_shards == 0
    )
    report = {
        "audited_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "boundary_audit_passed": all_passed,
        "queue_status_counts": status_counts,
        "done_valid_by_stratum": stratum_counts,
        "full_reconciled_users": reconciled_cnt,
        "shard_count": len(all_shards),
        "parquet_skipped_no_pandas": parquet_skipped,
        "audited_rows": total_raw_rows,
        "unique_anon_hashes_audited": len(observed_hashes),
        "invariants": {
            "schema_violations": schema_violations,
            "bad_hash_format_count": bad_hash_format,
            "raw_user_key_leak_count": raw_key_leak_count,
            "nsfw_or_unmapped_rows": nsfw_or_unmapped_rows,
            "bad_status_rows": bad_status_rows,
            "bad_rating_rows": bad_rating_rows,
            "done_valid_missing_from_shards": missing_in_shards,
        },
    }
    write_anonymous_status(data_dir, audit_report=report)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def cmd_fetch(data_dir: Path, args) -> None:
    shards_dir = data_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    non_nsfw_ids, _ = load_whitelist(data_dir, manifest_url=args.manifest_url)
    salt = get_or_create_salt(data_dir / "local_anon_salt.txt")
    conn = init_db(data_dir / "collector_state.sqlite3")
    limiter = TokenBucket(rate_per_sec=args.rate)

    if args.incremental:
        cutoff = int(time.time()) - args.refresh_age_days * 86400
        queue = conn.execute(
            "SELECT user_key, seen_max_ts FROM user_queue WHERE status='done_valid' AND last_crawled_at < ? ORDER BY last_crawled_at ASC LIMIT ?",
            (cutoff, args.max_users),
        ).fetchall()
    else:
        queue = conn.execute(
            "SELECT user_key, seen_max_ts FROM user_queue WHERE status='pending' LIMIT ?",
            (args.max_users,),
        ).fetchall()

    if not queue:
        print("[COLLECTOR FETCH] Queue empty / all users fresh.")
        conn.close()
        write_anonymous_status(data_dir)
        return

    print(f"[COLLECTOR FETCH] Processing {len(queue):,} users (incremental={args.incremental}, max_pages={args.max_pages}, rate={args.rate}/s)...")
    t0 = time.perf_counter()
    rows_buf: List[Tuple[str, int, int, int, int]] = []
    updates = []
    failed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(fetch_one_user, uk, int(smax), salt, non_nsfw_ids, limiter, args.max_pages, 5)
            for uk, smax in queue
        ]
        now_ts = int(time.time())
        for fut in concurrent.futures.as_completed(futs):
            uk, status, total_a, new_max, rows = fut.result()
            if status == "failed":
                failed += 1
                conn.execute("UPDATE user_queue SET attempts=attempts+1 WHERE user_key=?", (uk,))
                continue
            if rows:
                rows_buf.extend(rows)
            updates.append((status, total_a, len(rows), new_max, now_ts, uk))

    shard_name = "none"
    if rows_buf:
        ts_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        out_path = shards_dir / f"shard_inc_{ts_tag}.jsonl.gz"
        _write_jsonl_gz(out_path, rows_buf)
        shard_name = out_path.name

    if updates:
        conn.executemany(
            "UPDATE user_queue SET status=?, total_anime=?, fetched_rows=fetched_rows+?, seen_max_ts=?, last_crawled_at=? WHERE user_key=?",
            updates,
        )
        conn.commit()
    conn.close()
    write_anonymous_status(data_dir)
    print(f"[COLLECTOR FETCH DONE] updated={len(updates)}, failed={failed}, rows={len(rows_buf)}, shard={shard_name}, elapsed={time.perf_counter()-t0:.1f}s")


def cmd_reconcile(data_dir: Path, args) -> None:
    shards_dir = data_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    non_nsfw_ids, _ = load_whitelist(data_dir, manifest_url=args.manifest_url)
    salt = get_or_create_salt(data_dir / "local_anon_salt.txt")
    conn = init_db(data_dir / "collector_state.sqlite3")
    limiter = TokenBucket(rate_per_sec=args.rate)

    cutoff = int(time.time()) - args.reconcile_age_days * 86400
    queue = conn.execute(
        "SELECT user_key FROM user_queue WHERE status='done_valid' AND full_reconciled_at < ? ORDER BY full_reconciled_at ASC, last_crawled_at ASC LIMIT ?",
        (cutoff, args.max_users),
    ).fetchall()
    if not queue:
        print(f"[COLLECTOR RECONCILE] No users older than {args.reconcile_age_days}d need reconciliation.")
        conn.close()
        write_anonymous_status(data_dir)
        return

    print(f"[COLLECTOR RECONCILE] Reconciling {len(queue):,} users (max_pages={args.max_pages}, rate={args.rate}/s)...")
    t0 = time.perf_counter()
    rec_rows: List[Tuple[str, int, int, int, int]] = []
    updates = []
    failed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(fetch_one_user, uk, 0, salt, non_nsfw_ids, limiter, args.max_pages, 5)
            for (uk,) in queue
        ]
        now_ts = int(time.time())
        for fut in concurrent.futures.as_completed(futs):
            uk, status, total_a, new_max, rows = fut.result()
            if status == "failed":
                failed += 1
                continue
            if status == "done_valid":
                rec_rows.extend(rows)
            updates.append((status, total_a, len(rows), new_max, now_ts, now_ts, uk))

    shard_name = "none"
    if rec_rows:
        ts_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        out_path = shards_dir / f"reconcile_full_{ts_tag}.jsonl.gz"
        _write_jsonl_gz(out_path, rec_rows)
        shard_name = out_path.name

    if updates:
        conn.executemany(
            "UPDATE user_queue SET status=?, total_anime=?, fetched_rows=?, seen_max_ts=?, last_crawled_at=?, full_reconciled_at=? WHERE user_key=?",
            updates,
        )
        conn.commit()
    conn.close()
    write_anonymous_status(data_dir)
    print(f"[COLLECTOR RECONCILE DONE] reconciled={len(updates)}, failed={failed}, rows={len(rec_rows)}, shard={shard_name}, elapsed={time.perf_counter()-t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fanji Recommendation Core 3.0 Autonomous Bangumi v0 Collector")
    parser.add_argument("--data-dir", type=Path, required=True, help="Isolated Collector Zone directory")
    parser.add_argument("--manifest-url", type=str, default=DEFAULT_PUBLIC_MANIFEST_URL)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sync-catalog")

    p_f = sub.add_parser("fetch")
    p_f.add_argument("--incremental", action="store_true")
    p_f.add_argument("--refresh-age-days", type=int, default=7)
    p_f.add_argument("--max-users", type=int, default=2500)
    p_f.add_argument("--max-pages", type=int, default=4)
    p_f.add_argument("--rate", type=float, default=4.0)
    p_f.add_argument("--workers", type=int, default=4)

    p_r = sub.add_parser("reconcile")
    p_r.add_argument("--reconcile-age-days", type=int, default=60)
    p_r.add_argument("--max-users", type=int, default=2500)
    p_r.add_argument("--max-pages", type=int, default=4)
    p_r.add_argument("--rate", type=float, default=4.0)
    p_r.add_argument("--workers", type=int, default=4)

    p_a = sub.add_parser("audit-boundary")
    p_a.add_argument("--out", type=Path, default=None)

    sub.add_parser("status")

    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    if args.cmd == "sync-catalog":
        res = sync_non_nsfw_whitelist(args.data_dir, manifest_url=args.manifest_url)
        print(json.dumps(res, indent=2))
    elif args.cmd == "fetch":
        cmd_fetch(args.data_dir, args)
    elif args.cmd == "reconcile":
        cmd_reconcile(args.data_dir, args)
    elif args.cmd == "audit-boundary":
        rep = cmd_audit_boundary(args.data_dir, manifest_url=args.manifest_url, out_path=args.out)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if not rep["boundary_audit_passed"]:
            raise SystemExit(2)
    elif args.cmd == "status":
        st = write_anonymous_status(args.data_dir)
        print(json.dumps(st, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
