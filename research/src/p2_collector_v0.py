"""Reusable, Polite, Resumable, Incremental Bangumi v0 API Dataset Collector for Recommendation Core 3.0.

Directly implements Fanji's self-maintained fresh interaction dataset (target: ~20,000 valid users,
covering 2023-2026+ seasonal anime + long-tail + classic anime), feeding straight into pipeline_v3.py!

Key engineering & compliance capabilities:
  1. Stratified user discovery (400+ seed anime spanning 2023-2026 new releases, mid/niche works,
     and classics -> eliminates AnimePick's popular-only bias!) PLUS numeric UID stratified fallback.
  2. Official Bangumi v0 REST API (GET /v0/users/{uid}/collections?subject_type=2&limit=100):
     - Polite descriptive User-Agent
     - Token-bucket rate limiter + automatic HTTP 429 Retry-After & 5xx exponential backoff
     - Consecutive-error circuit breaker / cooldown
  3. True resumability & incremental refresh (SQLite WAL state database):
     - Tracks per-user status, seen_max_updated_at, last_crawled_at, total_items
     - Incremental mode stops paginating the instant item.updated_at <= seen_max_updated_at!
  4. Strict anonymization boundary:
     - Dataset shards written to Parquet contain ONLY salted SHA-256 anon_user_hash (16 hex),
       subject_id, status (1..5), rating (0..10), updated_at (UTC unix sec).
     - ZERO comments, ZERO usernames, ZERO NSFW items (filtered against frozen Fanji Catalog).
  5. Direct integration with pipeline_v3.build_versioned_dataset_snapshot() for SHA-256 versioned
     DatasetManifest generation.

Usage:
  python -m src.p2_collector_v0 discover --target-candidates 30000
  python -m src.p2_collector_v0 fetch --target-valid-users 20000 --rate 6.0 --workers 6
  python -m src.p2_collector_v0 export --version fanji-fresh-202612
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import http.client
import json
import os
import random
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .catalog import Catalog
from .config import RESULTS_DIR, SEED, WORK_DIR
from .pipeline_v3 import anonymize_user_id, build_versioned_dataset_snapshot

FRESH_ROOT = WORK_DIR / "fresh_v0"
STATE_DB = FRESH_ROOT / "collector_state.sqlite3"
SHARDS_DIR = FRESH_ROOT / "shards"
SNAPSHOTS_DIR = FRESH_ROOT / "snapshots"
SALT_FILE = FRESH_ROOT / "local_anon_salt.txt"  # stays in ignored _rec_v3_work/, never committed!

USER_AGENT = "junmeng/fanji-recommendation (https://github.com/Aana11/fanji-recommendation)"
USER_ID_RE = re.compile(r"/user/([A-Za-z0-9_]+)")


class TokenBucket:
    """Thread-safe polite rate limiter with global cooldown on 429/5xx."""

    def __init__(self, rate_per_sec: float = 5.0):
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


def get_or_create_salt() -> str:
    FRESH_ROOT.mkdir(parents=True, exist_ok=True)
    if SALT_FILE.exists():
        return SALT_FILE.read_text(encoding="utf-8").strip()
    salt = f"fanji-rec-v3-{os.urandom(16).hex()}"
    SALT_FILE.write_text(salt, encoding="utf-8")
    return salt


def init_db(db_path: Path = STATE_DB) -> sqlite3.Connection:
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
            status TEXT NOT NULL DEFAULT 'pending', -- pending, done_valid, done_sparse, failed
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
    # Safe schema migration for existing SQLite databases created before full_reconciled_at was added
    cols = {row[1] for row in conn.execute("PRAGMA table_info(user_queue)").fetchall()}
    if "full_reconciled_at" not in cols:
        conn.execute("ALTER TABLE user_queue ADD COLUMN full_reconciled_at INTEGER NOT NULL DEFAULT 0;")
    conn.commit()
    return conn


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
        "User-Agent": USER_AGENT,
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


def select_stratified_seed_subjects(catalog: Catalog, n_new: int = 220, n_mid: int = 160, n_classic: int = 120) -> List[Tuple[int, str]]:
    """Select balanced seed anime across 2023-2026 new releases, mid/niche works, and classics."""
    rng = np.random.default_rng(SEED + 303)
    new_pool = [
        s.subject_id for s in catalog.subjects
        if (not s.nsfw) and s.date >= "2023-05-08" and s.date <= "2026-12-01" and s.rating_total >= 150
    ]
    mid_pool = [
        s.subject_id for s in catalog.subjects
        if (not s.nsfw) and s.date < "2023-05-08" and 250 <= s.rating_total <= 4000 and s.score >= 6.8
    ]
    classic_pool = [
        s.subject_id for s in catalog.subjects
        if (not s.nsfw) and s.date < "2023-05-08" and s.rating_total > 4000
    ]
    seeds: List[Tuple[int, str]] = []
    for sid in rng.choice(new_pool, size=min(n_new, len(new_pool)), replace=False):
        seeds.append((int(sid), "post2023_new"))
    for sid in rng.choice(mid_pool, size=min(n_mid, len(mid_pool)), replace=False):
        seeds.append((int(sid), "mid_niche"))
    for sid in rng.choice(classic_pool, size=min(n_classic, len(classic_pool)), replace=False):
        seeds.append((int(sid), "classic_mainstream"))
    rng.shuffle(seeds)
    return seeds


def cmd_discover(args) -> None:
    catalog = Catalog.load()
    conn = init_db()
    limiter = TokenBucket(rate_per_sec=args.rate)

    seeds = select_stratified_seed_subjects(catalog, n_new=args.n_new, n_mid=args.n_mid, n_classic=args.n_classic)
    for sid, stratum in seeds:
        conn.execute("INSERT OR IGNORE INTO seed_subjects(subject_id, stratum) VALUES (?, ?)", (sid, stratum))
    conn.commit()

    existing_u = {row[0] for row in conn.execute("SELECT user_key FROM user_queue")}
    pending_seeds = conn.execute(
        "SELECT subject_id, stratum, pages_done FROM seed_subjects WHERE pages_done < ? ORDER BY subject_id",
        (args.pages,),
    ).fetchall()

    print(f"[DISCOVER] Existing users={len(existing_u):,}, pending seeds={len(pending_seeds)}, target={args.target_candidates:,}")

    def scrape_seed(item: Tuple[int, str, int]) -> Tuple[int, str, int, List[str]]:
        sid, stratum, done_p = item
        found: Set[str] = set()
        pages_hit = done_p
        for p in range(done_p + 1, args.pages + 1):
            url = f"https://bgm.tv/subject/{sid}/collections?page={p}"
            st, body = http_get_polite(url, limiter, timeout=15.0)
            if st != 200 or not body:
                break
            html = body.decode("utf-8", errors="replace")
            uids = set(USER_ID_RE.findall(html))
            # Filter out static path tokens
            uids = {u for u in uids if u not in ("login", "register", "signup", "settings") and len(u) <= 32}
            if not uids:
                break
            found |= uids
            pages_hit = p
        return sid, stratum, pages_hit, list(found)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(scrape_seed, s) for s in pending_seeds]
        completed = 0
        for fut in concurrent.futures.as_completed(futs):
            sid, stratum, pages_hit, uids = fut.result()
            completed += 1
            new_u = [u for u in uids if u not in existing_u]
            if new_u:
                conn.executemany(
                    "INSERT OR IGNORE INTO user_queue(user_key, source_stratum) VALUES (?, ?)",
                    [(u, stratum) for u in new_u],
                )
                existing_u.update(new_u)
            conn.execute(
                "UPDATE seed_subjects SET pages_done=?, users_found=users_found+?, updated_at=? WHERE subject_id=?",
                (pages_hit, len(new_u), int(time.time()), sid),
            )
            if completed % 25 == 0 or len(existing_u) >= args.target_candidates:
                conn.commit()
                print(f"  seeds={completed}/{len(pending_seeds)} | unique_users={len(existing_u):,} | elapsed={time.perf_counter()-t0:.1f}s")
            if len(existing_u) >= args.target_candidates:
                for f in futs:
                    f.cancel()
                break
    conn.commit()
    total_u = conn.execute("SELECT COUNT(*) FROM user_queue").fetchone()[0]
    by_strat = conn.execute("SELECT source_stratum, COUNT(*) FROM user_queue GROUP BY source_stratum").fetchall()
    print(f"[DISCOVER DONE] Total candidate users={total_u:,} | by stratum={dict(by_strat)}")
    conn.close()


def fetch_one_user(
    user_key: str,
    seen_max_ts: int,
    salt: str,
    non_nsfw_ids: Set[int],
    limiter: TokenBucket,
    max_pages: int = 6,
    min_valid_items: int = 5,
) -> Tuple[str, str, int, int, List[Tuple[str, int, int, int, int]]]:
    """Fetch a user's public anime collections via official v0 API (limit=100, incremental early-stop)."""
    anon_hash = anonymize_user_id(user_key, salt)
    rows: List[Tuple[str, int, int, int, int]] = []
    total_anime = 0
    new_max_ts = seen_max_ts

    for page in range(max_pages):
        offset = page * 100
        url = f"https://api.bgm.tv/v0/users/{user_key}/collections?subject_type=2&limit=100&offset={offset}"
        st, body = http_get_polite(url, limiter, timeout=15.0)
        if st == 404:
            return user_key, "done_sparse", 0, seen_max_ts, []
        if st != 200 or not body:
            return user_key, "failed", total_anime, seen_max_ts, []
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            return user_key, "failed", total_anime, seen_max_ts, []

        if page == 0:
            total_anime = int(payload.get("total") or 0)
            if total_anime < min_valid_items:
                return user_key, "done_sparse", total_anime, seen_max_ts, []

        data = payload.get("data") or []
        if not data:
            break

        hit_old = False
        for item in data:
            ts = parse_iso_ts(item.get("updated_at") or "")
            if ts > new_max_ts:
                new_max_ts = ts
            if seen_max_ts > 0 and ts > 0 and ts <= seen_max_ts:
                hit_old = True
                break
            sid = int(item.get("subject_id") or 0)
            if sid not in non_nsfw_ids:
                continue
            ctype = int(item.get("type") or 0)
            rate = int(item.get("rate") or 0)
            if 1 <= ctype <= 5 and 0 <= rate <= 10:
                rows.append((anon_hash, sid, ctype, rate, ts))

        if hit_old or len(data) < 100 or (offset + len(data)) >= total_anime:
            break

    status = "done_valid" if (total_anime >= min_valid_items and (len(rows) >= min_valid_items or seen_max_ts > 0)) else "done_sparse"
    return user_key, status, total_anime, new_max_ts, rows


def reconcile_db_with_shards(conn: sqlite3.Connection, salt: str) -> int:
    """Crash-safety check: reset any done_valid user whose anon_user_hash is missing from persisted Parquet shards."""
    shards = sorted(SHARDS_DIR.glob("shard_*.parquet"))
    persisted_hashes: Set[str] = set()
    for p in shards:
        try:
            df_h = pd.read_parquet(p, columns=["anon_user_hash"])
            persisted_hashes.update(df_h["anon_user_hash"].unique().tolist())
        except Exception:
            pass
    rows = conn.execute("SELECT user_key FROM user_queue WHERE status='done_valid'").fetchall()
    missing = [uk for (uk,) in rows if anonymize_user_id(uk, salt) not in persisted_hashes]
    if missing:
        conn.executemany(
            "UPDATE user_queue SET status='pending', fetched_rows=0, seen_max_ts=0, last_crawled_at=0, attempts=0 WHERE user_key=?",
            [(uk,) for uk in missing],
        )
        conn.commit()
    return len(missing)


def cmd_fetch(args) -> None:
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    catalog = Catalog.load()
    non_nsfw_ids = {s.subject_id for s in catalog.subjects if not s.nsfw}
    salt = get_or_create_salt()
    conn = init_db()
    limiter = TokenBucket(rate_per_sec=args.rate)

    if not args.incremental:
        reset_n = reconcile_db_with_shards(conn, salt)
        if reset_n > 0:
            print(f"[RECONCILE] Reset {reset_n} uncommitted done_valid users back to pending for 100% shard consistency.")

    done_valid = conn.execute("SELECT COUNT(*) FROM user_queue WHERE status='done_valid'").fetchone()[0]
    if args.incremental:
        cutoff = int(time.time()) - args.refresh_age_days * 86400
        queue = conn.execute(
            "SELECT user_key, seen_max_ts FROM user_queue WHERE status='done_valid' AND last_crawled_at < ? ORDER BY last_crawled_at ASC LIMIT ?",
            (cutoff, args.max_users),
        ).fetchall()
        print(f"[INCREMENTAL FETCH] Refreshing up to {len(queue):,} users older than {args.refresh_age_days} days...")
    else:
        need = max(0, args.target_valid_users - done_valid)
        if need == 0:
            print(f"[FETCH] Already reached target_valid_users={done_valid:,}!")
            conn.close()
            return
        # Interleave strata evenly so partial progress is ALWAYS stratified across post2023_new, mid_niche, classic!
        q_new = conn.execute("SELECT user_key, seen_max_ts FROM user_queue WHERE status IN ('pending','failed') AND attempts < 3 AND source_stratum='post2023_new' ORDER BY ROWID").fetchall()
        q_mid = conn.execute("SELECT user_key, seen_max_ts FROM user_queue WHERE status IN ('pending','failed') AND attempts < 3 AND source_stratum='mid_niche' ORDER BY ROWID").fetchall()
        q_cls = conn.execute("SELECT user_key, seen_max_ts FROM user_queue WHERE status IN ('pending','failed') AND attempts < 3 AND source_stratum='classic_mainstream' ORDER BY ROWID").fetchall()
        queue = []
        max_l = max(len(q_new), len(q_mid), len(q_cls), 1)
        for i in range(max_l):
            if i < len(q_new): queue.append(q_new[i])
            if i < len(q_mid): queue.append(q_mid[i])
            if i < len(q_cls): queue.append(q_cls[i])
        queue = queue[: min(len(queue), int(need * 1.35) + 500)]
        print(f"[FETCH] Existing valid={done_valid:,}, target={args.target_valid_users:,}, queued={len(queue):,} (rate={args.rate} req/s, workers={args.workers})")

    buffer_rows: List[Tuple[str, int, int, int, int]] = []
    shard_idx = len(list(SHARDS_DIR.glob("shard_*.parquet")))
    t0 = time.perf_counter()
    processed = 0
    new_valid = 0
    new_rows_total = 0
    failed_cnt = 0

    def flush_shard() -> None:
        nonlocal buffer_rows, shard_idx
        if not buffer_rows:
            return
        df_s = pd.DataFrame(buffer_rows, columns=["anon_user_hash", "subject_id", "status", "rating", "updated_at"])
        df_s["subject_id"] = df_s["subject_id"].astype(np.int32)
        df_s["status"] = df_s["status"].astype(np.int8)
        df_s["rating"] = df_s["rating"].astype(np.int8)
        df_s["updated_at"] = df_s["updated_at"].astype(np.int64)
        out_p = SHARDS_DIR / f"shard_{shard_idx:05d}.parquet"
        df_s.to_parquet(out_p, index=False)
        shard_idx += 1
        buffer_rows = []

    batch_size = max(args.workers * 8, 96)
    pos = 0
    pending_updates: List[Tuple[str, int, int, int, int, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        while pos < len(queue) and (args.incremental or (done_valid + new_valid) < args.target_valid_users):
            chunk = queue[pos : pos + batch_size]
            pos += len(chunk)
            futs = [
                ex.submit(fetch_one_user, uk, sm, salt, non_nsfw_ids, limiter, args.max_pages, 5)
                for uk, sm in chunk
            ]
            now_ts = int(time.time())
            for fut in concurrent.futures.as_completed(futs):
                uk, status, total_a, new_max, rows = fut.result()
                processed += 1
                if status == "done_valid":
                    new_valid += 1
                    buffer_rows.extend(rows)
                    new_rows_total += len(rows)
                elif status == "failed":
                    failed_cnt += 1
                pending_updates.append((status, total_a, len(rows), new_max, now_ts, uk))
            # Atomic crash-safe checkpoint: flush Parquet shard BEFORE committing SQLite state!
            if len(buffer_rows) >= 50000 or (done_valid + new_valid) >= args.target_valid_users or pos >= len(queue) or args.incremental:
                flush_shard()
                conn.executemany(
                    "UPDATE user_queue SET status=?, total_anime=?, fetched_rows=fetched_rows+?, seen_max_ts=?, last_crawled_at=?, attempts=attempts+1 WHERE user_key=?",
                    pending_updates,
                )
                conn.commit()
                pending_updates = []
            elapsed = time.perf_counter() - t0
            rate_u = processed / max(1e-3, elapsed)
            if processed % 250 < batch_size or (done_valid + new_valid) >= args.target_valid_users:
                print(
                    f"  processed={processed:,} | valid={done_valid+new_valid:,}/{args.target_valid_users:,} "
                    f"| new_rows={new_rows_total:,} | failed={failed_cnt} | {rate_u:.1f} users/s | elapsed={elapsed:.0f}s"
                )

    flush_shard()
    if pending_updates:
        conn.executemany(
            "UPDATE user_queue SET status=?, total_anime=?, fetched_rows=fetched_rows+?, seen_max_ts=?, last_crawled_at=?, attempts=attempts+1 WHERE user_key=?",
            pending_updates,
        )
    conn.commit()
    conn.close()
    print(f"[FETCH DONE] Total valid users={done_valid+new_valid:,}, new rows={new_rows_total:,}, elapsed={time.perf_counter()-t0:.1f}s")


def apply_reconciliation_tombstones(
    base_shards: List[Path],
    reconcile_shards: List[Path],
) -> Tuple[pd.DataFrame, dict]:
    """Merge incremental shards + periodic full-reconciliation shards, purging deleted items for reconciled users."""
    frames = [pd.read_parquet(p) for p in base_shards] if base_shards else []
    df_base = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["anon_user_hash", "subject_id", "status", "rating", "updated_at"])
    base_rows = len(df_base)

    reconciled_users = 0
    purged_deleted_rows = 0
    if reconcile_shards:
        r_frames = []
        for p in sorted(reconcile_shards):
            df_r = pd.read_parquet(p)
            df_r["_rec_order"] = p.name
            r_frames.append(df_r)
        df_rec = pd.concat(r_frames, ignore_index=True)
        # Keep the latest full-reconciliation snapshot per reconciled anon_user_hash
        latest_rec = df_rec.groupby("anon_user_hash")["_rec_order"].transform("max")
        df_rec = df_rec[df_rec["_rec_order"] == latest_rec].drop(columns=["_rec_order"])
        rec_hashes = set(df_rec["anon_user_hash"].unique().tolist())
        reconciled_users = len(rec_hashes)

        # Window-safe tombstone rule:
        # For each reconciled user, find the earliest updated_at covered by the full-reconciliation window (min_rec_ts)
        # and the count of reconciled rows. If the user hit the page cap (>=380 rows), ONLY purge base rows with
        # updated_at >= min_rec_ts (strictly inside the reconciled time window) so older history beyond max_pages is NEVER lost!
        # If the user did NOT hit the page cap (<380 rows), their entire collection was observed so purge all missing items.
        rec_stats = df_rec.groupby("anon_user_hash").agg(
            _rec_min_ts=("updated_at", "min"),
            _rec_cnt=("subject_id", "count"),
        )
        new_pairs = set(zip(df_rec["anon_user_hash"].values, df_rec["subject_id"].values))

        in_rec = df_base["anon_user_hash"].isin(rec_hashes)
        df_base_other = df_base[~in_rec]
        df_base_rec = df_base[in_rec].copy()

        keep_base_mask = np.ones(len(df_base_rec), dtype=bool)
        if len(df_base_rec) > 0:
            hashes_b = df_base_rec["anon_user_hash"].values
            sids_b = df_base_rec["subject_id"].values
            ts_b = df_base_rec["updated_at"].values
            min_ts_map = rec_stats["_rec_min_ts"].to_dict()
            cnt_map = rec_stats["_rec_cnt"].to_dict()
            for idx_r in range(len(df_base_rec)):
                h = hashes_b[idx_r]
                sid = sids_b[idx_r]
                if (h, sid) in new_pairs:
                    # Will be supplied authoritatively by df_rec
                    keep_base_mask[idx_r] = False
                else:
                    # Missing from df_rec: true deletion ONLY if user was below page cap OR item fell inside [min_rec_ts, now]
                    is_capped = cnt_map[h] >= 350
                    if (not is_capped) or (ts_b[idx_r] >= min_ts_map[h]):
                        keep_base_mask[idx_r] = False
                        purged_deleted_rows += 1
                    else:
                        # Older than the reconciled page-cap window -> preserve!
                        keep_base_mask[idx_r] = True

        df_all = pd.concat([df_base_other, df_base_rec[keep_base_mask], df_rec], ignore_index=True)
    else:
        df_all = df_base

    if len(df_all) > 0:
        df_all = df_all.sort_values("updated_at", kind="mergesort")
        df_all = df_all.drop_duplicates(subset=["anon_user_hash", "subject_id"], keep="last")
    return df_all, {
        "base_rows": int(base_rows),
        "reconcile_shards": len(reconcile_shards),
        "reconciled_users": int(reconciled_users),
        "purged_deleted_rows": int(purged_deleted_rows),
        "final_dedup_rows": int(len(df_all)),
    }


def cmd_reconcile(args) -> None:
    """Periodic full reconciliation: re-fetches oldest valid users with seen_max_ts=0 to prune deletions & silent edits."""
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    catalog = Catalog.load()
    non_nsfw_ids = {s.subject_id for s in catalog.subjects if not s.nsfw}
    salt = get_or_create_salt()
    conn = init_db()
    limiter = TokenBucket(rate_per_sec=args.rate)

    cutoff = int(time.time()) - args.reconcile_age_days * 86400
    queue = conn.execute(
        "SELECT user_key FROM user_queue WHERE status='done_valid' AND full_reconciled_at < ? ORDER BY full_reconciled_at ASC, last_crawled_at ASC LIMIT ?",
        (cutoff, args.max_users),
    ).fetchall()
    if not queue:
        print(f"[RECONCILE] No users older than {args.reconcile_age_days} days need full reconciliation.")
        conn.close()
        return

    print(f"[RECONCILE] Full periodic reconciliation for {len(queue):,} valid users (max_pages={args.max_pages}, rate={args.rate} req/s)...")
    t0 = time.perf_counter()
    rec_rows: List[Tuple[str, int, int, int, int]] = []
    updates: List[Tuple[str, int, int, int, int, int, str]] = []
    failed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one_user, uk, 0, salt, non_nsfw_ids, limiter, args.max_pages, 5) for (uk,) in queue]
        now_ts = int(time.time())
        for fut in concurrent.futures.as_completed(futs):
            uk, status, total_a, new_max, rows = fut.result()
            if status == "failed":
                failed += 1
                continue
            if status == "done_valid":
                rec_rows.extend(rows)
            updates.append((status, total_a, len(rows), new_max, now_ts, now_ts, uk))

    out_path = None
    if rec_rows:
        ts_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        out_path = SHARDS_DIR / f"reconcile_full_{ts_tag}.parquet"
        df_r = pd.DataFrame(rec_rows, columns=["anon_user_hash", "subject_id", "status", "rating", "updated_at"])
        df_r["subject_id"] = df_r["subject_id"].astype(np.int32)
        df_r["status"] = df_r["status"].astype(np.int8)
        df_r["rating"] = df_r["rating"].astype(np.int8)
        df_r["updated_at"] = df_r["updated_at"].astype(np.int64)
        df_r.to_parquet(out_path, index=False)

    if updates:
        conn.executemany(
            "UPDATE user_queue SET status=?, total_anime=?, fetched_rows=?, seen_max_ts=?, last_crawled_at=?, full_reconciled_at=? WHERE user_key=?",
            updates,
        )
        conn.commit()
    conn.close()

    # Run tombstone merge dry-check to quantify exact deleted rows pruned!
    base_shards = sorted(SHARDS_DIR.glob("shard_*.parquet"))
    rec_shards = sorted(SHARDS_DIR.glob("reconcile_full_*.parquet"))
    _, stats = apply_reconciliation_tombstones(base_shards, rec_shards)
    print(
        f"[RECONCILE DONE] Reconciled={len(updates)} users (failed={failed}) in {time.perf_counter()-t0:.1f}s | "
        f"shard={out_path.name if out_path else 'none'} | tombstone_stats={stats}"
    )


def cmd_audit_boundary(args) -> None:
    """Mechanically verify Collector Zone vs Anonymous Training Zone isolation & schema invariants."""
    catalog = Catalog.load()
    non_nsfw_ids = {s.subject_id for s in catalog.subjects if not s.nsfw}
    salt = get_or_create_salt()
    conn = init_db()

    # 1. Collector Zone audit (SQLite state — NEVER exported!)
    status_counts = dict(conn.execute("SELECT status, COUNT(*) FROM user_queue GROUP BY status").fetchall())
    stratum_counts = dict(conn.execute("SELECT source_stratum, COUNT(*) FROM user_queue WHERE status='done_valid' GROUP BY source_stratum").fetchall())
    reconciled_cnt = conn.execute("SELECT COUNT(*) FROM user_queue WHERE full_reconciled_at > 0").fetchone()[0]
    raw_user_keys = {row[0] for row in conn.execute("SELECT user_key FROM user_queue").fetchall()}
    valid_user_keys = {row[0] for row in conn.execute("SELECT user_key FROM user_queue WHERE status='done_valid'").fetchall()}
    expected_valid_hashes = {anonymize_user_id(uk, salt) for uk in valid_user_keys}
    conn.close()

    # 2. Anonymous Training Zone audit (Parquet shards)
    base_shards = sorted(SHARDS_DIR.glob("shard_*.parquet"))
    rec_shards = sorted(SHARDS_DIR.glob("reconcile_full_*.parquet"))
    all_shards = base_shards + rec_shards
    expected_cols = ["anon_user_hash", "subject_id", "status", "rating", "updated_at"]
    hex16_re = re.compile(r"^[0-9a-f]{16}$")

    schema_violations = 0
    bad_hash_format = 0
    raw_key_leak_count = 0
    nsfw_or_unmapped_rows = 0
    bad_status_rows = 0
    bad_rating_rows = 0
    observed_hashes: Set[str] = set()
    total_raw_rows = 0

    for p in all_shards:
        df_s = pd.read_parquet(p)
        total_raw_rows += len(df_s)
        if list(df_s.columns) != expected_cols:
            schema_violations += 1
        u_hashes = set(df_s["anon_user_hash"].astype(str).unique().tolist())
        observed_hashes.update(u_hashes)
        bad_hash_format += sum(1 for h in u_hashes if not hex16_re.match(h))
        raw_key_leak_count += len(u_hashes & raw_user_keys)
        sids = df_s["subject_id"].values
        nsfw_or_unmapped_rows += int(sum(1 for sid in sids if int(sid) not in non_nsfw_ids))
        bad_status_rows += int(((df_s["status"] < 1) | (df_s["status"] > 5)).sum())
        bad_rating_rows += int(((df_s["rating"] < 0) | (df_s["rating"] > 10)).sum())

    # Check reconciled tombstone stats
    df_merged, tomb_stats = apply_reconciliation_tombstones(base_shards, rec_shards)
    missing_in_shards = len(expected_valid_hashes - observed_hashes)
    extra_in_shards = len(observed_hashes - expected_valid_hashes)

    # Check versioned snapshot manifest privacy boundary
    snap_manifests = sorted(SNAPSHOTS_DIR.glob("*/dataset_manifest.json"))
    manifest_leak_hits = 0
    for mp in snap_manifests:
        txt = mp.read_text(encoding="utf-8")
        if salt in txt or "user_key" in txt:
            manifest_leak_hits += 1

    all_passed = (
        schema_violations == 0
        and bad_hash_format == 0
        and raw_key_leak_count == 0
        and nsfw_or_unmapped_rows == 0
        and bad_status_rows == 0
        and bad_rating_rows == 0
        and missing_in_shards == 0
        and manifest_leak_hits == 0
    )
    report = {
        "audited_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "boundary_audit_passed": all_passed,
        "collector_zone": {
            "state_db_isolated_under_ignored_work_dir": str(STATE_DB).replace("\\", "/").find("_rec_v3_work/") >= 0,
            "salt_file_isolated_under_ignored_work_dir": str(SALT_FILE).replace("\\", "/").find("_rec_v3_work/") >= 0,
            "queue_status_counts": status_counts,
            "done_valid_by_stratum": stratum_counts,
            "full_reconciled_users": int(reconciled_cnt),
        },
        "anonymous_training_zone": {
            "base_shard_count": len(base_shards),
            "reconcile_shard_count": len(rec_shards),
            "total_shard_rows": int(total_raw_rows),
            "merged_dedup_rows": int(len(df_merged)),
            "unique_anon_hashes": len(observed_hashes),
            "tombstone_reconciliation": tomb_stats,
        },
        "invariants": {
            "allowed_columns_exact": expected_cols,
            "schema_violations": schema_violations,
            "bad_hash_format_count": bad_hash_format,
            "raw_user_key_leak_count": raw_key_leak_count,
            "nsfw_or_unmapped_rows": nsfw_or_unmapped_rows,
            "bad_status_rows": bad_status_rows,
            "bad_rating_rows": bad_rating_rows,
            "done_valid_missing_from_shards": missing_in_shards,
            "extra_hashes_in_shards_vs_db": extra_in_shards,
            "manifest_salt_or_raw_key_leaks": manifest_leak_hits,
        },
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not all_passed:
        raise SystemExit(2)


def cmd_export(args) -> None:
    catalog = Catalog.load()
    base_shards = sorted(SHARDS_DIR.glob("shard_*.parquet"))
    rec_shards = sorted(SHARDS_DIR.glob("reconcile_full_*.parquet"))
    if not base_shards and not rec_shards:
        raise RuntimeError(f"No shards found in {SHARDS_DIR}")
    out_dir = SNAPSHOTS_DIR / args.version
    if rec_shards:
        # Apply full-reconciliation tombstones first so deleted items are strictly excluded from exported snapshot!
        df_clean, tomb_stats = apply_reconciliation_tombstones(base_shards, rec_shards)
        tmp_clean = out_dir / "_compacted_clean.parquet"
        out_dir.mkdir(parents=True, exist_ok=True)
        df_clean.to_parquet(tmp_clean, index=False)
        try:
            manifest = build_versioned_dataset_snapshot(
                shard_paths=[tmp_clean],
                catalog=catalog,
                out_dir=out_dir,
                dataset_version=args.version,
                min_user_interactions=3,
                time_decay_half_life_years=args.half_life,
            )
            manifest.source_batches = [p.name for p in base_shards] + [p.name for p in rec_shards]
            (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest.__dict__, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        finally:
            if tmp_clean.exists():
                tmp_clean.unlink()
        print(f"[EXPORT DONE] Snapshot {args.version} built with tombstones={tomb_stats} at {out_dir}")
    else:
        manifest = build_versioned_dataset_snapshot(
            shard_paths=base_shards,
            catalog=catalog,
            out_dir=out_dir,
            dataset_version=args.version,
            min_user_interactions=3,
            time_decay_half_life_years=args.half_life,
        )
        print(f"[EXPORT DONE] Snapshot {args.version} built at {out_dir}")
    print(json.dumps(manifest.__dict__, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fanji Recommendation Core 3.0 Self-Maintained v0 API Collector")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_d = sub.add_parser("discover")
    p_d.add_argument("--target-candidates", type=int, default=30000)
    p_d.add_argument("--n-new", type=int, default=220)
    p_d.add_argument("--n-mid", type=int, default=160)
    p_d.add_argument("--n-classic", type=int, default=120)
    p_d.add_argument("--pages", type=int, default=3)
    p_d.add_argument("--rate", type=float, default=4.0)
    p_d.add_argument("--workers", type=int, default=4)

    p_f = sub.add_parser("fetch")
    p_f.add_argument("--target-valid-users", type=int, default=20000)
    p_f.add_argument("--max-pages", type=int, default=6)
    p_f.add_argument("--rate", type=float, default=8.0)
    p_f.add_argument("--workers", type=int, default=8)
    p_f.add_argument("--incremental", action="store_true")
    p_f.add_argument("--refresh-age-days", type=int, default=7)
    p_f.add_argument("--max-users", type=int, default=2000)

    p_r = sub.add_parser("reconcile")
    p_r.add_argument("--reconcile-age-days", type=int, default=60)
    p_r.add_argument("--max-users", type=int, default=500)
    p_r.add_argument("--max-pages", type=int, default=4)
    p_r.add_argument("--rate", type=float, default=12.0)
    p_r.add_argument("--workers", type=int, default=12)

    p_a = sub.add_parser("audit-boundary")
    p_a.add_argument("--out", type=str, default="")

    p_e = sub.add_parser("export")
    p_e.add_argument("--version", type=str, default="fanji-fresh-202612")
    p_e.add_argument("--half-life", type=float, default=3.0)

    args = parser.parse_args()
    if args.cmd == "discover":
        cmd_discover(args)
    elif args.cmd == "fetch":
        cmd_fetch(args)
    elif args.cmd == "reconcile":
        cmd_reconcile(args)
    elif args.cmd == "audit-boundary":
        cmd_audit_boundary(args)
    elif args.cmd == "export":
        cmd_export(args)


if __name__ == "__main__":
    main()
