"""Fixed-route overseas Bangumi v0 public collection proxy (pure Python stdlib, loopback-only).

Privacy & safety invariants:
  - Listens ONLY on 127.0.0.1 (accessed via restricted SSH forward + shared bearer key).
  - Fixed read-only public routes only; strict username/UID regex validation.
  - Zero disk persistence, zero username/collection logging, bounded in-memory 3-min LRU cache.
  - Polite token-bucket rate limiter + retry/backoff on 429/5xx.
"""
from __future__ import annotations

import argparse
import gzip
import hmac
import http.client
import json
import re
import threading
import time
import urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..collector import TokenBucket, http_get_polite, parse_iso_ts

USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")
CACHE_TTL_SEC = 180.0
CACHE_MAX_ENTRIES = 64
CACHE_MAX_COLLECTIONS = 20_000
MAX_PAGES = 100
PUBLIC_COLLECTION_BUDGET_SECONDS = 15


class BoundedTTLCache:
    def __init__(self, max_entries: int = CACHE_MAX_ENTRIES, ttl_sec: float = CACHE_TTL_SEC):
        self.max_entries = max_entries
        self.ttl_sec = ttl_sec
        self._lock = threading.Lock()
        self._store: OrderedDict[str, Tuple[float, dict]] = OrderedDict()

    def get(self, key: str) -> Optional[dict]:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            exp, val = item
            if now >= exp:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return val

    def set(self, key: str, val: dict) -> None:
        now = time.monotonic()
        with self._lock:
            self._store[key] = (now + self.ttl_sec, val)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries or (
                sum(len(entry[1]["collections"]) for entry in self._store.values()) > CACHE_MAX_COLLECTIONS
            ):
                self._store.popitem(last=False)

    def size(self) -> int:
        with self._lock:
            return len(self._store)


def fetch_public_user_collections(
    username: str,
    limiter: TokenBucket,
    max_pages: int = MAX_PAGES,
) -> Tuple[int, dict]:
    """Fetch public anime collections (subject_type=2) & public profile summary from api.bgm.tv."""
    deadline = time.monotonic() + PUBLIC_COLLECTION_BUDGET_SECONDS
    quoted = urllib.parse.quote(username, safe="")
    # Fetch public profile summary (best-effort)
    prof_url = f"https://api.bgm.tv/v0/users/{quoted}"
    p_status, p_body = http_get_polite(prof_url, limiter, timeout=3.0, max_retries=1)
    if p_status == 404:
        return 404, {"error": "USER_NOT_FOUND", "message": "未找到该 Bangumi 用户，请检查用户名或数字 ID"}
    profile = {"id": None, "username": username, "nickname": username}
    if p_status == 200 and p_body:
        try:
            pj = json.loads(p_body.decode("utf-8"))
            profile = {
                "id": pj.get("id"),
                "username": str(pj.get("username") or username),
                "nickname": str(pj.get("nickname") or pj.get("username") or username),
            }
        except Exception:
            pass

    # Fetch up to max_pages * 100 public anime collections (minimal fields only; zero comments!)
    collections: List[dict] = []
    total_anime = 0
    scanned_ids: set[int] = set()
    for page in range(max_pages):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        offset = page * 100
        c_url = f"https://api.bgm.tv/v0/users/{quoted}/collections?subject_type=2&limit=100&offset={offset}"
        st, body = http_get_polite(c_url, limiter, timeout=min(3.0, remaining), max_retries=1)
        if st == 404:
            return 404, {"error": "USER_NOT_FOUND", "message": "未找到该 Bangumi 用户"}
        if st == 403 or st == 401:
            return 403, {"error": "COLLECTION_PRIVATE", "message": "该用户收藏未公开"}
        if st != 200 or not body:
            if collections:
                break
            return 502, {"error": "UPSTREAM_UNAVAILABLE", "message": f"Bangumi API 暂时不可用 (HTTP {st})"}
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            return 502, {"error": "UPSTREAM_INVALID_JSON", "message": "上游返回格式异常"}
        if page == 0:
            total_anime = int(payload.get("total") or 0)
        items = payload.get("data") or []
        if not items:
            break
        for it in items:
            sid = int(it.get("subject_id") or 0)
            if sid <= 0 or sid in scanned_ids:
                continue
            scanned_ids.add(sid)
            if it.get("private") is True:
                continue
            c_type = int(it.get("type") or 0)
            rate = int(it.get("rate") or 0)
            ts = parse_iso_ts(it.get("updated_at") or "")
            if 1 <= c_type <= 5:
                collections.append({
                    "subjectId": sid,
                    "status": c_type,
                    "rating": max(0, min(10, rate)),
                    "updatedAt": ts,
                })
        if len(items) < 100 or (offset + len(items) >= total_anime):
            break

    return 200, {
        "profile": profile,
        "totalAnime": total_anime,
        "fetchedCount": len(collections),
        "truncated": total_anime > len(scanned_ids),
        "collections": collections,
        "fetchedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def make_handler(auth_key: str, collector_status_path: Optional[Path], rate_limit: float):
    limiter = TokenBucket(rate_per_sec=rate_limit)
    cache = BoundedTTLCache()
    started = time.monotonic()
    inflight_sem = threading.Semaphore(4)

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            # Never log usernames or request paths
            return

        def _send_json(self, status: int, data: dict) -> None:
            body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not auth_key:
                return True
            got = self.headers.get("X-Fanji-Proxy-Key") or ""
            return hmac.compare_digest(got.encode("utf-8"), auth_key.encode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            if path == "/health":
                self._send_json(200, {
                    "ok": True,
                    "service": "fanji-rec-bgm-proxy",
                    "uptimeSec": round(time.monotonic() - started, 1),
                    "cacheEntries": cache.size(),
                })
                return

            if not self._check_auth():
                self._send_json(401, {"error": "UNAUTHORIZED"})
                return

            if path == "/internal/v1/collector-status":
                if collector_status_path and collector_status_path.exists():
                    try:
                        data = json.loads(collector_status_path.read_text(encoding="utf-8"))
                        self._send_json(200, data)
                        return
                    except Exception:
                        pass
                self._send_json(200, {"available": False})
                return

            prefix = "/internal/v1/user-collections/"
            if path.startswith(prefix):
                username = urllib.parse.unquote(path[len(prefix):]).strip()
                if not USERNAME_RE.fullmatch(username):
                    self._send_json(400, {"error": "INVALID_USERNAME", "message": "用户名格式不合法"})
                    return
                cached = cache.get(username.lower())
                if cached is not None:
                    self._send_json(200, cached)
                    return
                if not inflight_sem.acquire(blocking=False):
                    self._send_json(503, {"error": "PROXY_BUSY", "message": "查询并发已满，请稍后重试"})
                    return
                try:
                    code, payload = fetch_public_user_collections(username, limiter, max_pages=MAX_PAGES)
                    if code == 200 and not payload["truncated"]:
                        cache.set(username.lower(), payload)
                    self._send_json(code, payload)
                finally:
                    inflight_sem.release()
                return

            self._send_json(404, {"error": "NOT_FOUND"})

    return ProxyHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Fanji Core 3.0 Overseas Bangumi Public Collection Proxy")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8448)
    parser.add_argument("--key-file", type=Path, default=None)
    parser.add_argument("--collector-status", type=Path, default=None)
    parser.add_argument("--rate", type=float, default=6.0)
    args = parser.parse_args()

    auth_key = args.key_file.read_text(encoding="utf-8").strip() if (args.key_file and args.key_file.exists()) else ""
    handler_cls = make_handler(auth_key, args.collector_status, args.rate)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    server.daemon_threads = True
    print(f"[fanji-rec-bgm-proxy] Listening on http://{args.host}:{args.port} (auth={'on' if auth_key else 'off'})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
