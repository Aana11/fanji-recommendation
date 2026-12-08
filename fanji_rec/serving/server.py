"""Production CPU Inference & Public Web Lab HTTP Server for Fanji Recommendation Core 3.0.

Architecture & Privacy Guarantees:
  - Pure NumPy + SciPy runtime (ZERO PyTorch dependency).
  - Automatic hot-reload (60s watcher + SIGHUP) when either the EmbeddingGemma/Archive
    catalog updates asynchronously OR the active Core30ModelPack symlink flips!
  - Atomic rollback support via `previous` symlink and `fanji_rec.serving.ctl`.
  - Strict privacy: NEVER logs or persists Bangumi usernames, IP addresses, or user
    collection histories. Only aggregate anonymous feedback votes are stored in SQLite.
  - Strict resource controls: bounded concurrency slots (503 on saturation), per-IP
    sliding-window rate limits (hashed key in RAM), 64 KiB request body cap, CORS allowlist.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import hmac
import json
import math
import os
import random
import re
import signal
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..catalog import Catalog, SubjectMeta
from ..constants import DEFAULT_USER_AGENT, STATUS_LABELS
from ..pack import Core30ServingEngine, SUPPORTED_ALGORITHMS

MAX_BODY_BYTES = 65536
MAX_CONCURRENT_INFERENCE = 4
USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")
ALLOWED_ORIGINS = (
    "https://aana11.github.io",
    "https://junmeng.work",
    "https://snapshot.junmeng.work",
)
LOCAL_ORIGIN_RE = re.compile(r"^https?://(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?$")
CANONICAL_COVER_RE = re.compile(
    r"^https://lain\.bgm\.tv/r/200/pic/cover/l/[0-9a-f]{2}/[0-9a-f]{2}/[A-Za-z0-9_-]+\.(?:jpg|jpeg|png|webp|gif)(?:\?[A-Za-z0-9._~%=&+-]{1,256})?$"
)

ALGORITHM_CATALOG = [
    {
        "id": "pareto",
        "name": "Core 3.0 Pareto",
        "badge": "正式默认",
        "family": "多路协同 + 零样本内容桥 + Pareto 重排",
        "summary": "EDLAE + Mult-VAE++ + ALS++ + Core 2.3 五路召回 (B=500)、活跃度自适应融合与 DCG 感知新番/长尾保底重排。",
    },
    {
        "id": "hybrid",
        "name": "Core 3.0 Hybrid",
        "badge": "纯相关性融合",
        "family": "多路协同 + 零样本内容桥",
        "summary": "关闭 Pareto 新番/长尾保底槽后的自适应协同语义融合，用于直接对照相关性与探索性的权衡。",
    },
    {
        "id": "edlae",
        "name": "EDLAE Compact",
        "badge": "闭式线性协同",
        "family": "Steck (KDD 2020) 低秩+残差",
        "summary": "Dropout 正则化闭式线性自编码器，SVD-192 + Top-80 稀疏残差 + 符号对齐零样本内容桥。",
    },
    {
        "id": "multvae",
        "name": "Mult-VAE++",
        "badge": "深度变分协同",
        "family": "双通道正/负反馈 VAE",
        "summary": "双通道正/负反馈稀疏编码器 + 余弦温度解码器 + EmbeddingGemma 零样本桥。",
    },
    {
        "id": "als",
        "name": "ALS++",
        "badge": "隐语义矩阵分解",
        "family": "度缩放正则加权 ALS",
        "summary": "128D 对数置信度与度缩放正则矩阵分解，支持冷启动实时闭式 Fold-In。",
    },
    {
        "id": "core23",
        "name": "Core 2.3",
        "badge": "纯内容语义基线",
        "family": "EmbeddingGemma 256D",
        "summary": "番迹现网内容基线：EmbeddingGemma 256D 球面多簇画像 + 标签/主创/口碑 + MMR 多样化。",
    },
]

# Curated anonymized sample personas using well-known public Bangumi subject IDs
SAMPLE_PERSONAS = [
    {
        "id": "scifi_thriller",
        "label": "科幻悬疑 / 硬核剧情向",
        "description": "偏好命运石之门、心理测量者、攻壳机动队、来自新世界与奇巧计程车",
        "collections": [
            {"subjectId": 10380, "status": 2, "rating": 10},   # Steins;Gate
            {"subjectId": 37685, "status": 2, "rating": 9},    # Psycho-Pass
            {"subjectId": 324, "status": 2, "rating": 9},      # Ghost in the Shell SAC
            {"subjectId": 37742, "status": 2, "rating": 9},    # Shinsekai Yori
            {"subjectId": 325585, "status": 2, "rating": 9},   # Odd Taxi
            {"subjectId": 845, "status": 2, "rating": 9},      # Monster
            {"subjectId": 265, "status": 2, "rating": 8},      # Evangelion
            {"subjectId": 10440, "status": 2, "rating": 9},    # Madoka Magica
            {"subjectId": 326, "status": 2, "rating": 8},      # Cowboy Bebop
            {"subjectId": 292970, "status": 2, "rating": 8},   # Cyberpunk Edgerunners
            {"subjectId": 364450, "status": 2, "rating": 8},   # Pluto / modern sci-fi
            {"subjectId": 18692, "status": 2, "rating": 8},    # Ergo Proxy / similar
        ],
    },
    {
        "id": "slice_of_life",
        "label": "日常治愈 / 青春音乐向",
        "description": "偏好孤独摇滚、吹响吧上低音号、轻音少女、冰菓与葬送的芙莉莲",
        "collections": [
            {"subjectId": 328609, "status": 2, "rating": 10},  # Bocchi the Rock!
            {"subjectId": 115908, "status": 2, "rating": 10},  # Hibike! Euphonium
            {"subjectId": 1424, "status": 2, "rating": 9},     # K-ON!
            {"subjectId": 27364, "status": 2, "rating": 9},    # Hyouka
            {"subjectId": 400602, "status": 2, "rating": 10},  # Frieren
            {"subjectId": 424883, "status": 2, "rating": 9},   # Girls Band Cry
            {"subjectId": 211567, "status": 2, "rating": 9},   # Yuru Camp
            {"subjectId": 23686, "status": 2, "rating": 9},    # Nichijou
            {"subjectId": 364522, "status": 2, "rating": 9},   # Skip and Loafer
            {"subjectId": 240038, "status": 2, "rating": 8},   # Sora yori mo Tooi Basho
        ],
    },
    {
        "id": "recent_seasonal",
        "label": "2024–2026 新番追更向",
        "description": "聚焦近年热门新番（测试新版数据覆盖与零样本新作推荐能力）",
        "collections": [
            {"subjectId": 400602, "status": 2, "rating": 9},   # Frieren
            {"subjectId": 425978, "status": 2, "rating": 9},   # Kusuriya no Hitorigoto
            {"subjectId": 395497, "status": 2, "rating": 9},   # Dungeon Meshi
            {"subjectId": 467461, "status": 2, "rating": 8},   # Dandadan
            {"subjectId": 424883, "status": 2, "rating": 9},   # Girls Band Cry
            {"subjectId": 443828, "status": 2, "rating": 8},   # Makeine
            {"subjectId": 464376, "status": 2, "rating": 8},   # Orb: On the Movements of the Earth
            {"subjectId": 404804, "status": 2, "rating": 8},   # Solo Leveling / recent
            {"subjectId": 389772, "status": 2, "rating": 8},   # Oshi no Ko
        ],
    },
    {
        "id": "arthouse_niche",
        "label": "文艺作者向 / 风格化佳作",
        "description": "偏好乒乓、四叠半神话大系、虫师、少女革命与奇诺之旅",
        "collections": [
            {"subjectId": 93044, "status": 2, "rating": 10},   # Ping Pong the Animation
            {"subjectId": 4019, "status": 2, "rating": 10},    # Tatami Galaxy
            {"subjectId": 340, "status": 2, "rating": 10},     # Mushishi
            {"subjectId": 10381, "status": 2, "rating": 9},    # Mawaru Penguindrum
            {"subjectId": 1948, "status": 2, "rating": 9},     # Kino's Journey
            {"subjectId": 842, "status": 2, "rating": 9},      # Serial Experiments Lain
            {"subjectId": 292, "status": 2, "rating": 9},      # FLCL
            {"subjectId": 1851, "status": 2, "rating": 9},     # Angel's Egg / Mononoke
            {"subjectId": 793, "status": 2, "rating": 9},      # Haibane Renmei
            {"subjectId": 311, "status": 2, "rating": 9},      # Millennium Actress
        ],
    },
]


def _get_process_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


class RateLimiter:
    """In-memory per-IP sliding-window rate limiter using ephemeral salted hashes (never logged)."""

    def __init__(self, max_requests: int, window_sec: float = 60.0):
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._salt = os.urandom(16)
        self._lock = threading.Lock()
        self._hits: Dict[str, deque] = {}

    def allow(self, client_key: str) -> Tuple[bool, int]:
        key = hashlib.blake2b(self._salt + client_key.encode("utf-8", errors="ignore"), digest_size=8).hexdigest()
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            if len(self._hits) > 4096:
                stale = [k for k, dq in self._hits.items() if not dq or dq[-1] < cutoff]
                for k in stale:
                    self._hits.pop(k, None)
            dq = self._hits.setdefault(key, deque())
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                retry_after = max(1, int(self.window_sec - (now - dq[0])))
                return False, retry_after
            dq.append(now)
            return True, 0


class CoverLookup:
    """Read-only lookup into Fanji's mirrored cover DB (`https://images.junmeng.work/...`) with graceful fallback."""

    def __init__(self, cover_db_path: Optional[Path], image_origin: str = "https://images.junmeng.work"):
        self.cover_db_path = cover_db_path
        self.image_origin = image_origin.rstrip("/")

    def lookup(self, subject_ids: Sequence[int]) -> Dict[int, str]:
        if not subject_ids or self.cover_db_path is None or not self.cover_db_path.exists():
            return {}
        ids = [int(x) for x in subject_ids if int(x) > 0]
        if not ids:
            return {}
        try:
            uri = self.cover_db_path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=0.25)) as db:
                rows = db.execute(
                    "SELECT id, status, active_path, source FROM subjects WHERE id IN (SELECT value FROM json_each(?)) "
                    "AND status NOT IN ('missing', 'revoked')",
                    (json.dumps(ids),),
                ).fetchall()
            out: Dict[int, str] = {}
            for sid, status, active_path, source in rows:
                if status == "ready" and isinstance(active_path, str) and active_path.startswith("v1/covers/"):
                    out[int(sid)] = f"{self.image_origin}/{active_path}"
                elif isinstance(source, str) and CANONICAL_COVER_RE.fullmatch(source):
                    out[int(sid)] = source
            return out
        except Exception:
            return {}


class FeedbackStore:
    """Strictly anonymous feedback & blind-test vote ledger (zero usernames, zero IPs, zero histories)."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS card_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    subject_id INTEGER NOT NULL,
                    vote TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS blind_votes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    algo_a TEXT NOT NULL,
                    algo_b TEXT NOT NULL,
                    winner TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def record_card_vote(self, model_version: str, algorithm: str, subject_id: int, vote: str) -> None:
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT INTO card_feedback(model_version, algorithm, subject_id, vote, created_at) VALUES(?,?,?,?,?)",
                (model_version, algorithm, int(subject_id), vote, int(time.time())),
            )

    def record_blind_vote(self, model_version: str, algo_a: str, algo_b: str, winner: str) -> None:
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT INTO blind_votes(model_version, algo_a, algo_b, winner, created_at) VALUES(?,?,?,?,?)",
                (model_version, algo_a, algo_b, winner, int(time.time())),
            )

    def stats(self) -> dict:
        with self._lock, self._connect() as db:
            card_rows = db.execute(
                "SELECT algorithm, vote, COUNT(*) FROM card_feedback GROUP BY algorithm, vote"
            ).fetchall()
            blind_rows = db.execute(
                "SELECT algo_a, algo_b, winner, COUNT(*) FROM blind_votes GROUP BY algo_a, algo_b, winner"
            ).fetchall()
            total_card = int(db.execute("SELECT COUNT(*) FROM card_feedback").fetchone()[0])
            total_blind = int(db.execute("SELECT COUNT(*) FROM blind_votes").fetchone()[0])

        by_algo: Dict[str, dict] = {
            a: {"like": 0, "dislike": 0, "seen": 0, "irrelevant": 0, "blindWins": 0, "blindLosses": 0, "blindTies": 0}
            for a in SUPPORTED_ALGORITHMS
        }
        for algo, vote, cnt in card_rows:
            if algo in by_algo and vote in by_algo[algo]:
                by_algo[algo][vote] += int(cnt)
        for a, b, winner, cnt in blind_rows:
            c = int(cnt)
            if winner == "a":
                if a in by_algo:
                    by_algo[a]["blindWins"] += c
                if b in by_algo:
                    by_algo[b]["blindLosses"] += c
            elif winner == "b":
                if b in by_algo:
                    by_algo[b]["blindWins"] += c
                if a in by_algo:
                    by_algo[a]["blindLosses"] += c
            elif winner == "tie":
                if a in by_algo:
                    by_algo[a]["blindTies"] += c
                if b in by_algo:
                    by_algo[b]["blindTies"] += c

        return {
            "totalCardVotes": total_card,
            "totalBlindVotes": total_blind,
            "byAlgorithm": by_algo,
        }


class EngineRuntime:
    """Thread-safe holder supporting zero-downtime hot-reload for BOTH Catalog and ModelPack updates."""

    def __init__(
        self,
        catalog_dir: Path,
        state_dir: Path,
        model_dir: Optional[Path] = None,
        cover_db_path: Optional[Path] = None,
        proxy_url: str = "",
        proxy_key: str = "",
    ):
        self.catalog_dir = Path(catalog_dir)
        self.state_dir = Path(state_dir)
        self.explicit_model_dir = Path(model_dir) if model_dir else None
        self.cover_lookup = CoverLookup(cover_db_path)
        self.feedback = FeedbackStore(self.state_dir / "feedback.sqlite3")
        self.proxy_url = proxy_url.rstrip("/")
        self.proxy_key = proxy_key
        self._blind_secret = os.urandom(32)

        self._lock = threading.RLock()
        self._engine: Optional[Core30ServingEngine] = None
        self._loaded_catalog_ver: int = 0
        self._loaded_pack_real: str = ""
        self._last_reload_utc: str = ""
        self._last_reload_error: str = ""
        self._reload_count: int = 0
        self._started_mono: float = time.monotonic()
        self._requests_served: int = 0
        self._collector_status_cache: Tuple[float, dict] = (0.0, {})

        self.reload(force=True)

    def _active_pack_dir(self) -> Path:
        if self.explicit_model_dir is not None:
            return self.explicit_model_dir.resolve()
        cur = self.state_dir / "current"
        if cur.exists():
            return cur.resolve()
        models_dir = self.state_dir / "models"
        if models_dir.exists():
            cands = sorted(d for d in models_dir.iterdir() if d.is_dir() and (d / "pack_manifest.json").exists())
            if cands:
                return cands[-1].resolve()
        raise FileNotFoundError(f"No active Core30ModelPack found under {self.state_dir}")

    def reload(self, force: bool = False) -> dict:
        """Check catalog manifest & active model pack; atomically reload if either changed."""
        try:
            manifest_raw = json.loads((self.catalog_dir / "manifest").read_text(encoding="utf-8"))
            cat_ver = int(manifest_raw.get("vectorVersion") or manifest_raw.get("baseVersion") or 0)
            pack_real = str(self._active_pack_dir())

            with self._lock:
                if (
                    not force
                    and self._engine is not None
                    and cat_ver == self._loaded_catalog_ver
                    and pack_real == self._loaded_pack_real
                ):
                    return {"reloaded": False, "catalogVectorVersion": cat_ver, "modelVersion": self._engine.manifest.get("model_version")}

            # Build replacement OUTSIDE the serving lock so live traffic never blocks!
            if self._engine is not None and cat_ver == self._loaded_catalog_ver:
                new_catalog = self._engine.catalog
                new_c23 = self._engine.core23
            else:
                new_catalog = Catalog.load(self.catalog_dir)
                new_c23 = None

            new_engine = Core30ServingEngine(
                Path(pack_real),
                catalog=new_catalog,
                core23_engine=new_c23,
                verify_sha=True,
                allow_async_catalog=True,
            )

            with self._lock:
                self._engine = new_engine
                self._loaded_catalog_ver = new_catalog.vector_version
                self._loaded_pack_real = pack_real
                self._last_reload_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                self._last_reload_error = ""
                self._reload_count += 1
            print(
                f"[fanji-rec-core] Loaded model={new_engine.manifest.get('model_version')} "
                f"catalog_v={new_catalog.vector_version} load={new_engine.load_time_sec:.2f}s "
                f"ram={new_engine.memory_footprint_mb()}MB bridged_new={new_engine.compatibility_report['zero_shot_bridged_items']}",
                flush=True,
            )
            return {"reloaded": True, "catalogVectorVersion": new_catalog.vector_version, "modelVersion": new_engine.manifest.get("model_version")}
        except Exception as exc:
            with self._lock:
                self._last_reload_error = f"{type(exc).__name__}: {exc}"
            print(f"[fanji-rec-core] Reload failed (keeping active engine): {exc}", flush=True)
            if self._engine is None:
                raise
            return {"reloaded": False, "error": str(exc)}

    def engine(self) -> Core30ServingEngine:
        with self._lock:
            assert self._engine is not None
            return self._engine

    def bump_requests(self) -> None:
        with self._lock:
            self._requests_served += 1

    def fetch_user_collections_via_proxy(self, username: str) -> Tuple[int, dict]:
        if not self.proxy_url:
            return 503, {"error": "PROXY_NOT_CONFIGURED", "message": "服务端未配置 Bangumi 公开收藏抓取通道"}
        url = f"{self.proxy_url}/internal/v1/user-collections/{urllib.parse.quote(username, safe='')}"
        headers = {"User-Agent": DEFAULT_USER_AGENT}
        if self.proxy_key:
            headers["X-Fanji-Proxy-Key"] = self.proxy_key
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as he:
            try:
                body = json.loads(he.read().decode("utf-8"))
            except Exception:
                body = {"error": f"HTTP_{he.code}", "message": f"上游返回 HTTP {he.code}"}
            return he.code, body
        except Exception as exc:
            return 502, {"error": "PROXY_ERROR", "message": f"获取 Bangumi 公开收藏失败: {type(exc).__name__}"}

    def get_collector_status(self) -> dict:
        now = time.monotonic()
        ts, cached = self._collector_status_cache
        if cached and now - ts < 300.0:
            return cached
        if not self.proxy_url:
            return {"available": False}
        try:
            headers = {"User-Agent": DEFAULT_USER_AGENT}
            if self.proxy_key:
                headers["X-Fanji-Proxy-Key"] = self.proxy_key
            req = urllib.request.Request(f"{self.proxy_url}/internal/v1/collector-status", headers=headers)
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self._collector_status_cache = (now, data)
            return data
        except Exception:
            return cached or {"available": False}

    def sign_blind_token(self, algo_a: str, algo_b: str, model_version: str) -> str:
        payload = json.dumps({"a": algo_a, "b": algo_b, "mv": model_version, "ts": int(time.time())}, separators=(",", ":")).encode("utf-8")
        b64 = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
        sig = hmac.new(self._blind_secret, b64.encode("ascii"), hashlib.sha256).hexdigest()[:24]
        return f"{b64}.{sig}"

    def verify_blind_token(self, token: str) -> Optional[dict]:
        if not token or "." not in token:
            return None
        b64, sig = token.split(".", 1)
        exp = hmac.new(self._blind_secret, b64.encode("ascii"), hashlib.sha256).hexdigest()[:24]
        if not hmac.compare_digest(sig, exp):
            return None
        pad = "=" * ((4 - len(b64) % 4) % 4)
        try:
            data = json.loads(base64.urlsafe_b64decode((b64 + pad).encode("ascii")).decode("utf-8"))
            if time.time() - int(data.get("ts", 0)) > 86400:
                return None
            return data
        except Exception:
            return None

    def installed_versions(self) -> List[dict]:
        models_dir = self.state_dir / "models"
        cur_name = Path(self._loaded_pack_real).name if self._loaded_pack_real else ""
        prev_link = self.state_dir / "previous"
        prev_name = prev_link.resolve().name if prev_link.exists() else ""
        out = []
        if models_dir.exists():
            for d in sorted(models_dir.iterdir()):
                mp = d / "pack_manifest.json"
                if d.is_dir() and mp.exists():
                    try:
                        m = json.loads(mp.read_text(encoding="utf-8"))
                        out.append({
                            "modelVersion": m.get("model_version", d.name),
                            "datasetVersion": m.get("dataset_version", ""),
                            "createdAtUtc": m.get("created_at_utc", ""),
                            "packFormat": m.get("hyperparams", {}).get("pack_format", "core30-fp16-v1"),
                            "isCurrent": d.name == cur_name,
                            "isRollbackTarget": d.name == prev_name,
                        })
                    except Exception:
                        pass
        return out

    def format_subject_card(self, sub: SubjectMeta, cover_url: str = "", explanation: Optional[dict] = None) -> dict:
        card = {
            "subjectId": sub.subject_id,
            "title": sub.display_title,
            "name": sub.name,
            "nameCn": sub.name_cn,
            "score": round(float(sub.score), 2),
            "ratingTotal": int(sub.rating_total),
            "rank": int(sub.rank),
            "date": sub.date,
            "platform": sub.platform,
            "studio": sub.studio,
            "tags": list(sub.content_tags[:6]),
            "coverUrl": cover_url,
            "episodes": sub.episodes,
            "filterTags": list(sub.tags[:100]),
            "metaTags": list(sub.meta_tags[:40]),
            "staff": dict(sub.staff),
            "seriesKey": sub.series_key,
            "seriesMemberIds": list(sub.series_member_ids),
            "relationKnown": sub.relation_known,
            "graphVersion": sub.graph_version,
            "relationType": sub.relation_type,
            "isMainline": sub.is_mainline,
            "predecessorIds": list(sub.predecessor_ids),
            "bgmUrl": f"https://bgm.tv/subject/{sub.subject_id}",
        }
        if explanation is not None:
            card["explanation"] = explanation
        return card

    def status_payload(self) -> dict:
        eng = self.engine()
        cat = eng.catalog
        man = eng.manifest
        hp = man.get("hyperparams", {})
        ds_sum = hp.get("dataset_summary", {})
        val_m = man.get("validation_metrics", {})
        with self._lock:
            uptime = round(time.monotonic() - self._started_mono, 1)
            reqs = self._requests_served
            last_rel = self._last_reload_utc
            last_err = self._last_reload_error
            rel_cnt = self._reload_count
        return {
            "service": "fanji-recommendation-core-v3",
            "version": "3.0.0",
            "status": "ok",
            "uptimeSec": uptime,
            "requestsServed": reqs,
            "processRssMb": _get_process_rss_mb(),
            "engineArrayRamMb": eng.memory_footprint_mb(),
            "packDiskMb": round(eng.pack_bytes / (1024 * 1024), 2),
            "loadTimeSec": round(eng.load_time_sec, 3),
            "reloadCount": rel_cnt,
            "lastReloadUtc": last_rel,
            "lastReloadError": last_err,
            "model": {
                "modelVersion": man.get("model_version", ""),
                "datasetVersion": man.get("dataset_version", ""),
                "createdAtUtc": man.get("created_at_utc", ""),
                "packFormat": eng.pack_format,
                "quantization": man.get("quantization", "fp16"),
                "qualityGatePassed": bool(man.get("quality_gate_passed", True)),
                "datasetSummary": ds_sum,
                "validationMetrics": val_m,
            },
            "catalog": {
                "vectorVersion": cat.vector_version,
                "embeddingModel": cat.manifest.get("model", "google/embeddinggemma-300m"),
                "dimension": int(cat.vectors.shape[1]),
                "archiveRevision": cat.manifest.get("source", {}).get("archiveRevision", ""),
                "generatedAtMs": cat.manifest.get("generatedAt", 0),
                "totalAnime": cat.n_items,
                "nonNsfwAnime": int(cat.non_nsfw_mask.sum()),
            },
            "asyncCompatibility": eng.compatibility_report,
            "installedModels": self.installed_versions(),
            "collector": self.get_collector_status(),
            "feedbackStats": self.feedback.stats(),
            "privacyPolicy": {
                "storesUserCollections": False,
                "logsUsernamesOrIps": False,
                "storesOnlyAnonymousLabVotes": True,
                "nsfwExcluded": True,
            },
        }


def _build_history_from_collections(
    collections: List[dict],
    catalog: Catalog,
) -> Tuple[List[Tuple[int, int, float]], List[float], dict]:
    history: List[Tuple[int, int, float]] = []
    timestamps: List[float] = []
    seen: set = set()
    status_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    dropped_unmapped = 0
    for item in collections[:600]:
        if not isinstance(item, dict):
            continue
        try:
            sid = int(item.get("subjectId") or item.get("subject_id") or 0)
            st = int(item.get("status") or item.get("type") or 2)
            rt = float(item.get("rating") or item.get("rate") or 0.0)
            ts = float(item.get("updatedAt") or item.get("updated_at") or 0.0)
        except (TypeError, ValueError, OverflowError):
            continue
        if st < 1 or st > 5 or not math.isfinite(rt) or not math.isfinite(ts):
            continue
        idx = catalog.id_to_idx.get(sid, -1)
        if idx < 0 or catalog.subjects[idx].nsfw:
            dropped_unmapped += 1
            continue
        if idx in seen:
            continue
        seen.add(idx)
        history.append((idx, st, max(0.0, min(10.0, rt))))
        timestamps.append(ts)
        status_counts[st] = status_counts.get(st, 0) + 1

    tier = "cold" if len(history) <= 14 else ("medium" if len(history) <= 49 else "active")
    return history, timestamps, {
        "matchedAnimeCount": len(history),
        "unmappedOrNsfwIgnored": dropped_unmapped,
        "activityTier": tier,
        "statusBreakdown": {STATUS_LABELS[k]: v for k, v in status_counts.items() if v > 0},
    }


def make_http_handler(runtime: EngineRuntime):
    infer_sem = threading.Semaphore(MAX_CONCURRENT_INFERENCE)
    infer_limiter = RateLimiter(max_requests=30, window_sec=60.0)
    read_limiter = RateLimiter(max_requests=120, window_sec=60.0)

    continuation_lock = threading.Lock()
    continuation_cache: Tuple[int, bytes, bytes] = (0, b"", b"")

    def continuation_response(catalog: Catalog) -> Tuple[bytes, bytes]:
        nonlocal continuation_cache
        with continuation_lock:
            version, raw, compressed = continuation_cache
            if version == catalog.vector_version and raw:
                return raw, compressed
            subjects = [sub for sub in catalog.subjects if not sub.nsfw and sub.relation_known
                        and sub.is_mainline and sub.relation_type != "ambiguous" and sub.predecessor_ids
                        and all(catalog.id_to_idx.get(sid) is not None
                                and not catalog.subjects[catalog.id_to_idx[sid]].nsfw
                                for sid in sub.predecessor_ids)]
            obj = {
                "catalogVectorVersion": catalog.vector_version,
                "items": [{
                    "subjectId": sub.subject_id, "name": sub.name, "nameCn": sub.name_cn,
                    "score": sub.score, "ratingTotal": sub.rating_total, "rank": sub.rank,
                    "date": sub.date, "platform": sub.platform, "episodes": sub.episodes,
                    "seriesKey": sub.series_key, "predecessorIds": sub.predecessor_ids,
                } for sub in subjects],
                "series": {key: [catalog.subjects[i].subject_id for i in catalog.series_to_indices[key]
                                 if not catalog.subjects[i].nsfw]
                           for key in sorted({sub.series_key for sub in subjects if sub.series_key})},
            }
            raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            compressed = gzip.compress(raw, compresslevel=5, mtime=0)
            continuation_cache = (catalog.vector_version, raw, compressed)
            return raw, compressed

    class RecHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            # Never log paths, usernames, IPs, or payloads
            return

        def _cors_origin(self) -> str:
            origin = (self.headers.get("Origin") or "").strip()
            if origin in ALLOWED_ORIGINS or LOCAL_ORIGIN_RE.match(origin):
                return origin
            return ""

        def _send_json(self, status: int, data: dict, cache_control: str = "no-store", extra_headers: Optional[dict] = None) -> None:
            raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._send_payload(status, raw, cache_control, extra_headers)

        def _send_payload(self, status: int, raw: bytes, cache_control: str,
                          extra_headers: Optional[dict] = None, compressed: bytes = b"") -> None:
            use_gzip = len(raw) >= 1024 and "gzip" in (self.headers.get("Accept-Encoding") or "").lower()
            body = (compressed or gzip.compress(raw, compresslevel=5)) if use_gzip else raw

            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding, Origin")
            else:
                self.send_header("Vary", "Origin")
            cors = self._cors_origin()
            if cors:
                self.send_header("Access-Control-Allow-Origin", cors)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Max-Age", "3600")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _client_key(self) -> str:
            return self.headers.get("X-Real-IP") or self.client_address[0]

        def _read_json_body(self) -> Optional[dict]:
            cl = self.headers.get("Content-Length")
            if not cl or not cl.isdigit():
                self._send_json(400, {"error": "INVALID_BODY", "message": "缺少有效的 JSON 请求体"})
                return None
            length = int(cl)
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "BODY_TOO_LARGE", "message": "请求体超过 64 KiB 限制"})
                return None
            raw = self.rfile.read(length)
            try:
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("expected JSON object")
                return obj
            except Exception:
                self._send_json(400, {"error": "INVALID_JSON", "message": "JSON 解析失败"})
                return None

        def _resolve_input_history(self, body: dict, eng: Core30ServingEngine) -> Tuple[Optional[dict], Optional[Tuple[List, List, dict, dict]]]:
            username = str(body.get("username") or "").strip()
            collections = body.get("collections")
            preset_id = str(body.get("presetId") or "").strip()
            source_meta: dict = {}

            if preset_id:
                preset = next((p for p in SAMPLE_PERSONAS if p["id"] == preset_id), None)
                if preset is None:
                    return {"status": 400, "error": "INVALID_PRESET", "message": "无效的示例画像 ID"}, None
                collections = preset["collections"]
                source_meta = {"source": "preset", "presetId": preset_id, "displayName": preset["label"]}
            elif username:
                if not USERNAME_RE.fullmatch(username):
                    return {"status": 400, "error": "INVALID_USERNAME", "message": "Bangumi 用户名或数字 ID 仅支持字母、数字与下划线（最长 64 字符）"}, None
                code, res = runtime.fetch_user_collections_via_proxy(username)
                if code != 200:
                    return {"status": code, **res}, None
                collections = res.get("collections") or []
                prof = res.get("profile") or {}
                source_meta = {
                    "source": "bangumi_public_v0",
                    "displayName": prof.get("nickname") or username,
                    "totalAnimeOnBangumi": res.get("totalAnime", len(collections)),
                    "fetchedCount": res.get("fetchedCount", len(collections)),
                    "truncated": bool(res.get("truncated", False)),
                }
            elif isinstance(collections, list):
                source_meta = {"source": "direct_collections", "displayName": "自定义收藏列表"}
            else:
                return {"status": 400, "error": "MISSING_INPUT", "message": "请提供 Bangumi 用户名/数字 ID、示例画像或收藏列表"}, None

            history, timestamps, stats = _build_history_from_collections(collections, eng.catalog)
            allow_empty = source_meta.get("source") == "direct_collections" and body.get("allowColdStart") is True
            if not history and not allow_empty:
                return {"status": 422, "error": "EMPTY_COLLECTION", "message": "未匹配到可用的非 NSFW 公开动画收藏记录"}, None
            return None, (history, timestamps, stats, source_meta)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            cors = self._cors_origin()
            if cors:
                self.send_header("Access-Control-Allow-Origin", cors)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Max-Age", "3600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/")
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/recommend/v3/health", "/health"):
                eng = runtime.engine()
                self._send_json(200, {
                    "ok": True,
                    "service": "fanji-recommendation-core-v3",
                    "modelVersion": eng.manifest.get("model_version", ""),
                    "catalogVectorVersion": eng.catalog.vector_version,
                })
                return

            ok, retry = read_limiter.allow(self._client_key())
            if not ok:
                self._send_json(429, {"error": "RATE_LIMITED", "retryAfterSec": retry}, extra_headers={"Retry-After": str(retry)})
                return

            if path in ("/recommend/v3/status", "/status"):
                self._send_json(200, runtime.status_payload(), cache_control="public, max-age=15")
                return

            if path in ("/recommend/v3/models", "/models"):
                eng = runtime.engine()
                self._send_json(200, {
                    "activeModelVersion": eng.manifest.get("model_version", ""),
                    "algorithms": ALGORITHM_CATALOG,
                    "installedModels": runtime.installed_versions(),
                }, cache_control="public, max-age=30")
                return

            if path in ("/recommend/v3/presets", "/presets"):
                self._send_json(200, {"presets": SAMPLE_PERSONAS}, cache_control="public, max-age=300")
                return

            if path in ("/recommend/v3/feedback/stats", "/feedback/stats"):
                self._send_json(200, runtime.feedback.stats(), cache_control="no-store")
                return

            if path in ("/recommend/v3/catalog/continuations", "/catalog/continuations"):
                catalog = runtime.engine().catalog
                raw, compressed = continuation_response(catalog)
                self._send_payload(200, raw, "public, max-age=3600", compressed=compressed)
                return

            if path in ("/recommend/v3/catalog/search", "/catalog/search"):
                q = (qs.get("q") or [""])[0][:80]
                limit = max(1, min(25, int((qs.get("limit") or ["12"])[0]) if (qs.get("limit") or ["12"])[0].isdigit() else 12))
                eng = runtime.engine()
                hits = eng.catalog.search_subjects(q, limit=limit)
                covers = runtime.cover_lookup.lookup([s.subject_id for s in hits])
                items = [
                    {
                        **runtime.format_subject_card(s, cover_url=covers.get(s.subject_id, "")),
                        "trainedInteractions": int(eng.item_train_counts[s.idx]),
                        "isZeroShotBridge": bool(eng.item_train_counts[s.idx] == 0),
                    }
                    for s in hits
                ]
                self._send_json(200, {"query": q, "items": items}, cache_control="public, max-age=60")
                return

            if path in ("/recommend/v3/similar", "/similar"):
                sid_str = (qs.get("subjectId") or qs.get("id") or [""])[0]
                if not sid_str.isdigit():
                    self._send_json(400, {"error": "INVALID_SUBJECT_ID", "message": "请提供有效的动画数字 ID"})
                    return
                mode = (qs.get("mode") or ["hybrid"])[0].lower()
                if mode not in ("hybrid", "cf", "semantic"):
                    mode = "hybrid"
                top_k_s = (qs.get("topK") or ["16"])[0]
                top_k = max(1, min(30, int(top_k_s) if top_k_s.isdigit() else 16))
                if not infer_sem.acquire(blocking=False):
                    self._send_json(503, {"error": "INFERENCE_BUSY"})
                    return
                try:
                    eng = runtime.engine()
                    sims, meta = eng.similar_items(int(sid_str), top_k=top_k, mode=mode)
                except KeyError:
                    self._send_json(404, {"error": "SUBJECT_NOT_FOUND", "message": "目录中未找到该非 NSFW 动画条目"})
                    return
                finally:
                    infer_sem.release()
                q_sub = eng.catalog.subjects[eng.catalog.id_to_idx[int(sid_str)]]
                all_sids = [q_sub.subject_id] + [r["subjectId"] for r in sims]
                covers = runtime.cover_lookup.lookup(all_sids)
                cards = []
                for r in sims:
                    sub = eng.catalog.subjects[r["idx"]]
                    card = runtime.format_subject_card(sub, cover_url=covers.get(sub.subject_id, ""))
                    card["similarity"] = {
                        "score": r["score"],
                        "cfSim": r["cfSim"],
                        "semanticSim": r["semanticSim"],
                        "sharedTags": r["sharedTags"],
                        "isZeroShotBridge": r["isZeroShotBridge"],
                    }
                    cards.append(card)
                runtime.bump_requests()
                self._send_json(200, {
                    "modelVersion": eng.manifest.get("model_version", ""),
                    "catalogVectorVersion": eng.catalog.vector_version,
                    "query": {
                        **runtime.format_subject_card(q_sub, cover_url=covers.get(q_sub.subject_id, "")),
                        "trainedInteractions": int(eng.item_train_counts[q_sub.idx]),
                        "isZeroShotBridge": bool(meta["queryIsZeroShotBridge"]),
                    },
                    "meta": meta,
                    "items": cards,
                })
                return

            self._send_json(404, {"error": "NOT_FOUND"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/")

            if path in ("/recommend/v3/feedback", "/feedback"):
                ok, retry = read_limiter.allow(self._client_key())
                if not ok:
                    self._send_json(429, {"error": "RATE_LIMITED", "retryAfterSec": retry}, extra_headers={"Retry-After": str(retry)})
                    return
                body = self._read_json_body()
                if body is None:
                    return
                eng = runtime.engine()
                mv = str(eng.manifest.get("model_version", ""))
                kind = str(body.get("kind") or "card_vote")
                if kind == "blind_vote":
                    tok = str(body.get("blindToken") or "")
                    winner = str(body.get("winner") or "").lower()
                    if winner not in ("a", "b", "tie"):
                        self._send_json(400, {"error": "INVALID_VOTE"})
                        return
                    dec = runtime.verify_blind_token(tok)
                    if dec is None:
                        self._send_json(400, {"error": "INVALID_BLIND_TOKEN"})
                        return
                    runtime.feedback.record_blind_vote(str(dec.get("mv") or mv), str(dec["a"]), str(dec["b"]), winner)
                    self._send_json(200, {
                        "recorded": True,
                        "revealed": {"A": dec["a"], "B": dec["b"]},
                        "stats": runtime.feedback.stats(),
                    })
                    return
                elif kind == "card_vote":
                    algo = str(body.get("algorithm") or "").lower()
                    vote = str(body.get("vote") or "").lower()
                    sid = body.get("subjectId")
                    if algo not in SUPPORTED_ALGORITHMS or vote not in ("like", "dislike", "seen", "irrelevant") or not isinstance(sid, int) or sid <= 0:
                        self._send_json(400, {"error": "INVALID_FEEDBACK_FIELDS"})
                        return
                    runtime.feedback.record_card_vote(mv, algo, sid, vote)
                    self._send_json(200, {"recorded": True, "stats": runtime.feedback.stats()})
                    return
                self._send_json(400, {"error": "INVALID_FEEDBACK_KIND"})
                return

            if path not in ("/recommend/v3/recommend", "/recommend", "/recommend/v3/compare", "/compare", "/recommend/v3/blind", "/blind"):
                self._send_json(404, {"error": "NOT_FOUND"})
                return

            ok, retry = infer_limiter.allow(self._client_key())
            if not ok:
                self._send_json(429, {"error": "RATE_LIMITED", "message": "请求过于频繁，请稍后再试", "retryAfterSec": retry}, extra_headers={"Retry-After": str(retry)})
                return

            body = self._read_json_body()
            if body is None:
                return

            if not infer_sem.acquire(blocking=False):
                self._send_json(503, {"error": "INFERENCE_BUSY", "message": "推理槽位已满，请稍后重试"})
                return

            try:
                eng = runtime.engine()
                err, resolved = self._resolve_input_history(body, eng)
                if err is not None:
                    code = int(err.pop("status", 400))
                    self._send_json(code, err)
                    return
                assert resolved is not None
                history, timestamps, u_stats, source_meta = resolved
                now_ts = time.time()
                prof = eng.core23.build_profile(history, timestamps=timestamps, now_ts=now_ts)
                c23_scores = eng.core23.score_all(prof, seed=42)
                top_tags = [t for t, w in sorted(prof.tag_affinity.items(), key=lambda kv: -kv[1]) if w > 0 and t in eng.core23.tag_to_items][:8]
                user_summary = {
                    **source_meta,
                    **u_stats,
                    "topTags": top_tags,
                    "tasteClusters": int(len(prof.cluster_vectors)),
                }

                requested_k = body.get("topK", 20)
                if type(requested_k) is not int:
                    self._send_json(400, {"error": "INVALID_TOP_K"})
                    return
                top_k = max(5, min(30, requested_k))

                if path in ("/recommend/v3/recommend", "/recommend"):
                    user_summary["coldStart"] = bool(prof.cold_start)
                    algo = str(body.get("algorithm") or "pareto").lower()
                    if algo not in SUPPORTED_ALGORITHMS:
                        self._send_json(400, {"error": "INVALID_ALGORITHM", "supported": list(SUPPORTED_ALGORITHMS)})
                        return
                    recs, info = eng.recommend_one(
                        history,
                        top_k=top_k,
                        algorithm=algo,
                        c23_scores=c23_scores,
                        c23_profile=prof,
                        timestamps=timestamps,
                        now_ts=now_ts,
                        include_explanations=bool(body.get("includeExplanations", True)),
                    )
                    sids = [eng.catalog.subjects[i].subject_id for i in recs]
                    covers = runtime.cover_lookup.lookup(sids)
                    cards = [
                        runtime.format_subject_card(
                            eng.catalog.subjects[i],
                            cover_url=covers.get(eng.catalog.subjects[i].subject_id, ""),
                            explanation=info["explanations"].get(i),
                        )
                        for i in recs
                    ]
                    runtime.bump_requests()
                    self._send_json(200, {
                        "modelVersion": eng.manifest.get("model_version", ""),
                        "catalogVectorVersion": eng.catalog.vector_version,
                        "algorithm": algo,
                        "latencyMs": info["latency_ms"],
                        "userProfile": user_summary,
                        "items": cards,
                    })
                    return

                if path in ("/recommend/v3/compare", "/compare"):
                    user_summary["coldStart"] = bool(prof.cold_start)
                    req_algos = body.get("algorithms") or list(SUPPORTED_ALGORITHMS)
                    algos = [str(a).lower() for a in req_algos if str(a).lower() in SUPPORTED_ALGORITHMS][:6]
                    if not algos:
                        algos = list(SUPPORTED_ALGORITHMS)
                    all_rec_indices: Dict[str, List[int]] = {}
                    all_info: Dict[str, dict] = {}
                    unique_sids = set()
                    t_cmp = time.perf_counter()
                    for a in algos:
                        recs, info = eng.recommend_one(
                            history,
                            top_k=top_k,
                            algorithm=a,
                            c23_scores=c23_scores,
                            c23_profile=prof,
                            timestamps=timestamps,
                            now_ts=now_ts,
                            include_explanations=True,
                        )
                        all_rec_indices[a] = recs
                        all_info[a] = info
                        for i in recs:
                            unique_sids.add(eng.catalog.subjects[i].subject_id)

                    covers = runtime.cover_lookup.lookup(list(unique_sids))
                    results_by_algo = {}
                    for a in algos:
                        recs = all_rec_indices[a]
                        exps = all_info[a]["explanations"]
                        new_cnt = sum(1 for i in recs if eng.item_train_counts[i] == 0)
                        niche_cnt = sum(1 for i in recs if eng.item_train_counts[i] > 0 and eng.catalog.rating_totals[i] < 2000)
                        results_by_algo[a] = {
                            "algorithm": a,
                            "latencyMs": all_info[a]["latency_ms"],
                            "zeroShotNewCount": new_cnt,
                            "nicheCount": niche_cnt,
                            "items": [
                                runtime.format_subject_card(
                                    eng.catalog.subjects[i],
                                    cover_url=covers.get(eng.catalog.subjects[i].subject_id, ""),
                                    explanation=exps.get(i),
                                )
                                for i in recs
                            ],
                        }

                    # Pairwise Jaccard overlap between algorithms
                    overlap = {}
                    for a in algos:
                        sa = set(all_rec_indices[a])
                        overlap[a] = {}
                        for b in algos:
                            sb = set(all_rec_indices[b])
                            overlap[a][b] = round(len(sa & sb) / max(1, len(sa | sb)), 3)

                    runtime.bump_requests()
                    self._send_json(200, {
                        "modelVersion": eng.manifest.get("model_version", ""),
                        "catalogVectorVersion": eng.catalog.vector_version,
                        "totalLatencyMs": round((time.perf_counter() - t_cmp) * 1000.0, 2),
                        "userProfile": user_summary,
                        "algorithms": algos,
                        "overlapMatrix": overlap,
                        "results": results_by_algo,
                    })
                    return

                if path in ("/recommend/v3/blind", "/blind"):
                    pair_req = body.get("pair")
                    if isinstance(pair_req, list) and len(pair_req) == 2 and all(str(x).lower() in SUPPORTED_ALGORITHMS for x in pair_req) and pair_req[0] != pair_req[1]:
                        chosen = [str(pair_req[0]).lower(), str(pair_req[1]).lower()]
                    else:
                        challenger = random.choice(["core23", "edlae", "multvae", "als", "hybrid"])
                        chosen = ["pareto", challenger]
                    random.shuffle(chosen)
                    algo_a, algo_b = chosen[0], chosen[1]

                    recs_a, info_a = eng.recommend_one(history, top_k=top_k, algorithm=algo_a, c23_scores=c23_scores, c23_profile=prof, timestamps=timestamps, now_ts=now_ts, include_explanations=False)
                    recs_b, info_b = eng.recommend_one(history, top_k=top_k, algorithm=algo_b, c23_scores=c23_scores, c23_profile=prof, timestamps=timestamps, now_ts=now_ts, include_explanations=False)

                    all_sids = list({eng.catalog.subjects[i].subject_id for i in recs_a + recs_b})
                    covers = runtime.cover_lookup.lookup(all_sids)
                    token = runtime.sign_blind_token(algo_a, algo_b, str(eng.manifest.get("model_version", "")))
                    runtime.bump_requests()
                    self._send_json(200, {
                        "modelVersion": eng.manifest.get("model_version", ""),
                        "blindToken": token,
                        "userProfile": user_summary,
                        "listA": [runtime.format_subject_card(eng.catalog.subjects[i], cover_url=covers.get(eng.catalog.subjects[i].subject_id, "")) for i in recs_a],
                        "listB": [runtime.format_subject_card(eng.catalog.subjects[i], cover_url=covers.get(eng.catalog.subjects[i].subject_id, "")) for i in recs_b],
                    })
                    return
            finally:
                infer_sem.release()

    return RecHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Fanji Recommendation Core 3.0 CPU Inference Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--catalog-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=None, help="Optional explicit model pack dir (overrides state-dir/current)")
    parser.add_argument("--cover-db", type=Path, default=Path("/srv/fanji-images/state/cover-cache.sqlite3"))
    parser.add_argument("--proxy-url", type=str, default="")
    parser.add_argument("--proxy-key-file", type=Path, default=None)
    parser.add_argument("--watch-interval", type=int, default=60)
    args = parser.parse_args()

    proxy_key = args.proxy_key_file.read_text(encoding="utf-8").strip() if (args.proxy_key_file and args.proxy_key_file.exists()) else ""
    runtime = EngineRuntime(
        catalog_dir=args.catalog_dir,
        state_dir=args.state_dir,
        model_dir=args.model_dir,
        cover_db_path=args.cover_db if args.cover_db.exists() else None,
        proxy_url=args.proxy_url,
        proxy_key=proxy_key,
    )

    stop_evt = threading.Event()

    def _watcher():
        while not stop_evt.wait(max(10, args.watch_interval)):
            runtime.reload(force=False)

    t_watch = threading.Thread(target=_watcher, daemon=True, name="catalog-model-watcher")
    t_watch.start()

    if hasattr(signal, "SIGHUP"):
        def _on_sighup(_signum, _frame):
            threading.Thread(target=lambda: runtime.reload(force=True), daemon=True).start()
        signal.signal(signal.SIGHUP, _on_sighup)

    handler_cls = make_http_handler(runtime)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    server.daemon_threads = True
    print(f"[fanji-rec-core] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        stop_evt.set()


if __name__ == "__main__":
    main()
