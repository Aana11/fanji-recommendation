"""Unified User Interest Profile, Pairwise Similarity, Similar-User Retrieval & Explanation Engine.

Reuses the exact loaded `Core30ServingEngine` artifacts (EmbeddingGemma 256D, EDLAE Compact 192D,
Mult-VAE++ 256D, ALS++ 128D) in pure NumPy/SciPy (ZERO PyTorch, < 0.5 MB extra RAM) so that both
the Fanji HarmonyOS client and the public Web Recommendation Lab share one unified engine.

Key capabilities:
  - Unified input normalization for BOTH sparse ID-only inputs (`subjectIds`) and rich collection
    histories (`collections` with status, rating, timestamps, negative signals).
  - Encoder-only pure-CPU user embedding extraction (~0.9 ms light / ~4.7 ms heavy / ~6.9 ms 500-item).
  - Population anisotropy centering + warm-coverage adaptive 4-way fusion (`Sem 0.12, EDLAE 0.08,
    MultVAE++ 0.25, ALS++ 0.55`, shifting smoothly toward EmbeddingGemma + zero-shot bridges on
    untrained-item-heavy users).
  - Monotonic logistic score calibration (validated ECE 0.023 vs 0.293 legacy uncalibrated) +
    empirical percentile + interpretable match tier + confidence score.
  - Versioned serializable `UserTasteProfile` with `update_profile()` incremental mutations
    (`upsert` / `remove`), model/catalog version compatibility checks, and compact fp16-base64 option.
  - Evidence-backed dual-user explanations: IDF-salience shared favorites, cross-anime semantic/CF
    bridges (even with zero direct overlap), shared tags/creators, rating agreement & clashes,
    and per-user signature unique works.
  - Fast exact pure-NumPy `UserProfileIndex` for similar-user retrieval across all 7 comparison modes.
"""
from __future__ import annotations

import base64
import json
import math
import sqlite3
import threading
import time
import zlib
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .catalog import Catalog
from .constants import (
    DIMENSION,
    SEED,
    STATUS_COLLECT,
    STATUS_DOING,
    STATUS_DROPPED,
    STATUS_LABELS,
    STATUS_ON_HOLD,
    STATUS_WISH,
)
from .core23 import Core23Profile
from .pack import Core30ServingEngine
from .scoring import build_negative_indices, build_user_vector

USER_SIM_SCHEMA_VERSION = 1
USER_SIM_ALGO_VERSION = "user-sim-v1.1"
# Full catalog history supported (no 2,000-item truncation!). Only raw malformed duplicate floods are capped.
MAX_SIMILARITY_HISTORY: Optional[int] = None
MAX_RAW_INPUT_ROWS = 50000
LOW_SAMPLE_SHRINKAGE_TAU = 6.0

USER_SIM_MODES = ("hybrid", "semantic", "cf", "edlae", "multvae", "als", "legacy576")


class ProfileVersionMismatchError(ValueError):
    """Raised when comparing vector-only profiles built under incompatible collaborative model versions."""

    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(message)
        self.details = details or {}

USER_SIM_MODE_CATALOG = [
    {
        "id": "hybrid",
        "name": "四路自适应融合",
        "badge": "研究推荐",
        "summary": "中心化 EmbeddingGemma + EDLAE + Mult-VAE++ + ALS++ 自适应融合，兼顾协同品味、语义泛化与未训练新番冷启动。",
    },
    {
        "id": "cf",
        "name": "三路协同画像",
        "badge": "纯协同",
        "summary": "仅使用中心化 ALS++ + Mult-VAE++ + EDLAE 协同空间，聚焦共同观看人群的隐式品味结构。",
    },
    {
        "id": "semantic",
        "name": "语义画像 (EmbeddingGemma)",
        "badge": "纯内容语义",
        "summary": "中心化 EmbeddingGemma 256D 语义质心 + 多兴趣簇对齐，对评分极性与冷启动新作最敏感。",
    },
    {
        "id": "als",
        "name": "ALS++ 128D",
        "badge": "隐语义分解",
        "summary": "128D 闭式加权矩阵分解 Fold-In（含零样本桥），单模型用户身份辨识度最高。",
    },
    {
        "id": "multvae",
        "name": "Mult-VAE++ 256D",
        "badge": "深度变分",
        "summary": "双通道正/负反馈变分编码器，检索枢纽偏差最低，偏好漂移场景稳健。",
    },
    {
        "id": "edlae",
        "name": "EDLAE 192D (IDF+桥)",
        "badge": "去噪线性",
        "summary": "IDF 加权闭式去噪自编码器 + 零样本语义桥，对细粒度共现和评分分歧敏感。",
    },
    {
        "id": "legacy576",
        "name": "旧版 576D 基线",
        "badge": "历史对照",
        "summary": "Core 3.0 早期未中心化 576D 拼接基线（不含 Mult-VAE++ 与分数校准），用于直接对照提升。",
    },
]

# Validation-fitted defaults from research/results/user_similarity/user_similarity_benchmark.json
FROZEN_USER_SIM_DEFAULTS = {
    "weights": {
        "semantic": 0.12,
        "edlae": 0.08,
        "multvae": 0.25,
        "als": 0.55,
    },
    "cf_only_weights": {
        "edlae": 0.12,
        "multvae": 0.33,
        "als": 0.55,
    },
    "cold_semantic_ceiling": 0.55,
    "warm_coverage_knee": 0.50,
    "edlae_idf_power": 0.35,
    "edlae_bridge_scale": 0.55,
    "calibration": {
        "version": "cal-v1-fresh202612",
        "slope_a": 14.3599,
        "intercept_b": -3.1231,
        "neg_quantiles": {
            "p10": -0.1401,
            "p25": -0.0784,
            "p50": -0.0029,
            "p75": 0.0797,
            "p90": 0.1637,
            "p95": 0.2173,
            "p99": 0.3321,
        },
    },
}

MATCH_TIERS = (
    (85.0, "soulmate", "灵魂共鸣", "两人的核心审美高度重合，在协同品味与内容语义上均呈现极强一致性。"),
    (68.0, "high", "高度契合", "两人在多个兴趣维度上高度相近，即使未看完全相同的作品也极易互相种草。"),
    (45.0, "moderate", "颇有共鸣", "两人存在清晰的共同审美交集，同时各自保留了鲜明的独立看番方向。"),
    (22.0, "partial", "部分交集", "两人在少数热门或特定题材上有交集，但整体看番口味差异较明显。"),
    (-1.0, "divergent", "风格迥异", "两人的动画品味处于不同象限，适合作为跨圈层探索参考。"),
)


def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12 or not math.isfinite(n):
        return np.zeros_like(v, dtype=np.float32)
    return (v / n).astype(np.float32)


def _center_l2(v: np.ndarray, mean_vec: np.ndarray) -> np.ndarray:
    if float(np.linalg.norm(v)) <= 1e-12:
        return np.zeros_like(v, dtype=np.float32)
    return _l2(v - mean_vec)


def _encode_vec_b64_fp16(v: np.ndarray) -> str:
    return base64.b64encode(np.asarray(v, dtype=np.float16).tobytes()).decode("ascii")


def _decode_vec(raw: object, expected_dim: int) -> np.ndarray:
    if isinstance(raw, str):
        arr = np.frombuffer(base64.b64decode(raw.encode("ascii")), dtype=np.float16).astype(np.float32)
        if len(arr) != expected_dim:
            raise ValueError(f"Expected vector dim {expected_dim}, got {len(arr)}")
        return arr.copy()
    if isinstance(raw, list):
        arr = np.asarray(raw, dtype=np.float32)
        if len(arr) != expected_dim:
            raise ValueError(f"Expected vector dim {expected_dim}, got {len(arr)}")
        return arr
    raise ValueError("Unsupported serialized vector format")


def _match_tier(score_100: float) -> Tuple[str, str, str]:
    for thresh, tid, label, desc in MATCH_TIERS:
        if score_100 >= thresh:
            return tid, label, desc
    return MATCH_TIERS[-1][1], MATCH_TIERS[-1][2], MATCH_TIERS[-1][3]


def _estimate_percentile(raw_sim: float, neg_q: Dict[str, float]) -> float:
    """Piecewise-linear monotonic percentile estimate against random-pair empirical quantiles."""
    pts = [
        (-1.0, 0.0),
        (float(neg_q.get("p10", -0.14)), 10.0),
        (float(neg_q.get("p25", -0.08)), 25.0),
        (float(neg_q.get("p50", 0.00)), 50.0),
        (float(neg_q.get("p75", 0.08)), 75.0),
        (float(neg_q.get("p90", 0.16)), 90.0),
        (float(neg_q.get("p95", 0.22)), 95.0),
        (float(neg_q.get("p99", 0.33)), 99.0),
        (max(0.55, float(neg_q.get("p99", 0.33)) + 0.20), 99.9),
    ]
    if raw_sim <= pts[0][0]:
        return 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if raw_sim <= x1:
            if x1 - x0 <= 1e-9:
                return y1
            frac = (raw_sim - x0) / (x1 - x0)
            return round(y0 + frac * (y1 - y0), 1)
    return 99.9


@dataclass
class NormalizedUserRecords:
    """Canonical representation of either sparse ID-only or rich collection user inputs."""

    records: List[Tuple[int, int, float, float]]  # (catalog_idx, status, rating, updated_ts)
    subject_rows: List[List[float]]               # [[subject_id, status, rating, updated_ts], ...]
    input_mode: str                               # "sparse_ids" | "rich_history"
    has_ratings: bool
    has_statuses: bool
    has_timestamps: bool
    has_negatives: bool
    unmapped_or_nsfw_ignored: int
    total_supplied: int
    truncated_by_input_cap: bool
    status_breakdown: Dict[str, int]


def normalize_user_records(
    catalog: Catalog,
    collections: Optional[Sequence] = None,
    subject_ids: Optional[Sequence[int]] = None,
    max_items: Optional[int] = MAX_SIMILARITY_HISTORY,
) -> NormalizedUserRecords:
    """Unify sparse subject-ID lists and rich collection histories (dicts or compact [sid,st,rt,ts] rows) without 2000-item truncation."""
    dedup: Dict[int, Tuple[int, int, float, float, int]] = {}
    unmapped = 0
    total_supplied = 0
    truncated = False
    has_ratings = False
    has_statuses = False
    has_timestamps = False
    has_negatives = False
    explicit_sparse = collections is None and subject_ids is not None

    eff_cap = max_items if (max_items is not None and max_items > 0) else MAX_RAW_INPUT_ROWS

    if subject_ids is not None:
        if len(subject_ids) > eff_cap:
            truncated = True
        for order_i, raw_sid in enumerate(subject_ids[:eff_cap]):
            total_supplied += 1
            try:
                sid = int(raw_sid)
            except (TypeError, ValueError):
                unmapped += 1
                continue
            idx = catalog.id_to_idx.get(sid, -1)
            if idx < 0 or catalog.subjects[idx].nsfw:
                unmapped += 1
                continue
            dedup[idx] = (sid, STATUS_COLLECT, 0.0, 0.0, order_i)

    if collections is not None:
        if len(collections) > eff_cap:
            truncated = True
        seen_statuses: Set[int] = set()
        for order_i, item in enumerate(collections[:eff_cap]):
            if isinstance(item, (list, tuple)) and len(item) >= 1:
                # Compact row format: [subjectId, status?, rating?, updatedAt?]
                total_supplied += 1
                try:
                    sid = int(item[0])
                    raw_st = item[1] if len(item) >= 2 else None
                    raw_rt = item[2] if len(item) >= 3 else None
                    raw_ts = item[3] if len(item) >= 4 else None
                except (TypeError, ValueError, OverflowError):
                    unmapped += 1
                    continue
            elif isinstance(item, dict):
                if item.get("private") is True or item.get("isPrivate") is True:
                    continue
                total_supplied += 1
                try:
                    sid = int(item.get("subjectId") or item.get("subject_id") or 0)
                except (TypeError, ValueError, OverflowError):
                    unmapped += 1
                    continue
                raw_st = item.get("status") if item.get("status") is not None else item.get("type")
                raw_rt = item.get("rating") if item.get("rating") is not None else item.get("rate")
                raw_ts = (
                    item.get("interestAt")
                    if item.get("interestAt") is not None
                    else (
                        item.get("updatedAt")
                        if item.get("updatedAt") is not None
                        else item.get("updated_at")
                    )
                )
            else:
                continue

            try:
                st = int(raw_st) if raw_st is not None else STATUS_COLLECT
                rt = float(raw_rt) if raw_rt is not None else 0.0
                ts = float(raw_ts) if raw_ts is not None else 0.0
            except (TypeError, ValueError, OverflowError):
                unmapped += 1
                continue
            if st < 1 or st > 5 or not math.isfinite(rt) or not math.isfinite(ts):
                unmapped += 1
                continue
            rt = max(0.0, min(10.0, rt))
            # Normalize millisecond timestamps cleanly to seconds
            if ts > 1e12:
                ts = ts / 1000.0
            idx = catalog.id_to_idx.get(sid, -1)
            if idx < 0 or catalog.subjects[idx].nsfw:
                unmapped += 1
                continue
            if raw_st is not None:
                seen_statuses.add(st)
            if rt > 0:
                has_ratings = True
            if ts > 0:
                has_timestamps = True
            if st == STATUS_DROPPED or (1.0 <= rt <= 4.0):
                has_negatives = True
            prev = dedup.get(idx)
            # Keep newer timestamp if both have timestamps; otherwise keep later row
            if prev is None or (ts > 0 and ts >= prev[3]) or (ts == 0 and prev[3] == 0):
                dedup[idx] = (sid, st, rt, ts, order_i)
        if len(seen_statuses) >= 2 or (seen_statuses and not seen_statuses.issubset({STATUS_COLLECT})):
            has_statuses = True

    ordered = sorted(dedup.items(), key=lambda kv: (kv[1][3], kv[1][4], kv[0]))
    records: List[Tuple[int, int, float, float]] = []
    subject_rows: List[List[float]] = []
    status_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    for idx, (sid, st, rt, ts, _) in ordered:
        records.append((int(idx), int(st), float(rt), float(ts)))
        subject_rows.append([int(sid), int(st), round(float(rt), 2), int(ts) if ts > 0 else 0])
        status_counts[st] = status_counts.get(st, 0) + 1

    is_rich = (not explicit_sparse) and (has_ratings or has_statuses or has_timestamps or has_negatives)
    input_mode = "rich_history" if is_rich else "sparse_ids"

    return NormalizedUserRecords(
        records=records,
        subject_rows=subject_rows,
        input_mode=input_mode,
        has_ratings=has_ratings,
        has_statuses=has_statuses,
        has_timestamps=has_timestamps,
        has_negatives=has_negatives,
        unmapped_or_nsfw_ignored=unmapped,
        total_supplied=total_supplied,
        truncated_by_input_cap=truncated,
        status_breakdown={STATUS_LABELS[k]: v for k, v in status_counts.items() if v > 0},
    )


@dataclass
class UserTasteProfile:
    """Versioned, serializable user taste profile supporting multi-space comparison & incremental updates."""

    model_version: str
    catalog_vector_version: int
    calibration_version: str
    profile_algo_version: str = USER_SIM_ALGO_VERSION
    profile_schema_version: int = USER_SIM_SCHEMA_VERSION
    created_at_utc: str = ""
    updated_at_utc: str = ""

    # Input & cohort summary
    input_mode: str = "rich_history"
    has_ratings: bool = False
    has_statuses: bool = False
    has_timestamps: bool = False
    has_negatives: bool = False
    matched_count: int = 0
    positive_count: int = 0
    negative_count: int = 0
    rated_count: int = 0
    warm_count: int = 0
    warm_coverage: float = 0.0
    unmapped_or_nsfw_ignored: int = 0
    truncated_by_input_cap: bool = False
    activity_tier: str = "cold"
    niche_score: float = 1.0
    diversity_score: float = 0.0
    drift_score: float = 0.0
    recent_strength: float = 0.0
    status_breakdown: Dict[str, int] = field(default_factory=dict)
    top_tags: List[str] = field(default_factory=list)
    top_creators: List[str] = field(default_factory=list)
    anchor_subjects: List[dict] = field(default_factory=list)

    # Multi-space unit representations (centered + raw)
    fused_vec: np.ndarray = field(default_factory=lambda: np.zeros(832, dtype=np.float32))
    cf_vec: np.ndarray = field(default_factory=lambda: np.zeros(576, dtype=np.float32))
    legacy576_vec: np.ndarray = field(default_factory=lambda: np.zeros(576, dtype=np.float32))
    sem_centered: np.ndarray = field(default_factory=lambda: np.zeros(DIMENSION, dtype=np.float32))
    sem_raw: np.ndarray = field(default_factory=lambda: np.zeros(DIMENSION, dtype=np.float32))
    sem_recent: np.ndarray = field(default_factory=lambda: np.zeros(DIMENSION, dtype=np.float32))
    edlae_centered: np.ndarray = field(default_factory=lambda: np.zeros(192, dtype=np.float32))
    edlae_raw: np.ndarray = field(default_factory=lambda: np.zeros(192, dtype=np.float32))
    multvae_centered: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.float32))
    als_centered: np.ndarray = field(default_factory=lambda: np.zeros(128, dtype=np.float32))
    cluster_vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, DIMENSION), dtype=np.float32))
    cluster_weights: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))

    # Adaptive weights actually used for this user
    effective_weights: Dict[str, float] = field(default_factory=dict)

    # Compact incremental ledger & linear sufficient statistics
    subject_rows: List[List[float]] = field(default_factory=list)  # [[sid, status, rating, ts], ...]
    edlae_raw_sum: np.ndarray = field(default_factory=lambda: np.zeros(192, dtype=np.float32))
    sem_long_sum: np.ndarray = field(default_factory=lambda: np.zeros(DIMENSION, dtype=np.float32))

    def vector_for_mode(self, mode: str) -> np.ndarray:
        m = (mode or "hybrid").lower().strip()
        if m == "hybrid":
            return self.fused_vec
        if m == "cf":
            return self.cf_vec
        if m == "semantic":
            return self.sem_centered
        if m == "edlae":
            return self.edlae_centered
        if m == "multvae":
            return self.multvae_centered
        if m == "als":
            return self.als_centered
        if m == "legacy576":
            return self.legacy576_vec
        raise ValueError(f"Unsupported user similarity mode '{mode}'. Choose from {USER_SIM_MODES}")

    def summary_dict(self) -> dict:
        return {
            "inputMode": self.input_mode,
            "hasRatings": self.has_ratings,
            "hasStatuses": self.has_statuses,
            "hasTimestamps": self.has_timestamps,
            "hasNegatives": self.has_negatives,
            "matchedAnimeCount": self.matched_count,
            "positiveCount": self.positive_count,
            "negativeCount": self.negative_count,
            "ratedCount": self.rated_count,
            "warmCollaborativeCount": self.warm_count,
            "warmCoverage": round(self.warm_coverage, 4),
            "unmappedOrNsfwIgnored": self.unmapped_or_nsfw_ignored,
            "truncatedByInputCap": self.truncated_by_input_cap,
            "activityTier": self.activity_tier,
            "nicheScore": round(self.niche_score, 4),
            "diversityScore": round(self.diversity_score, 4),
            "driftScore": round(self.drift_score, 4),
            "recentStrength": round(self.recent_strength, 4),
            "tasteClusters": int(len(self.cluster_vectors)),
            "statusBreakdown": dict(self.status_breakdown),
            "topTags": list(self.top_tags),
            "topCreators": list(self.top_creators),
            "effectiveWeights": dict(self.effective_weights),
            "anchorSubjects": list(self.anchor_subjects),
        }

    def to_dict(
        self,
        include_vectors: bool = True,
        include_incremental_state: bool = True,
        compact_fp16: bool = True,
    ) -> dict:
        out: dict = {
            "profileSchemaVersion": self.profile_schema_version,
            "profileAlgoVersion": self.profile_algo_version,
            "modelVersion": self.model_version,
            "catalogVectorVersion": self.catalog_vector_version,
            "calibrationVersion": self.calibration_version,
            "createdAtUtc": self.created_at_utc,
            "updatedAtUtc": self.updated_at_utc,
            "summary": self.summary_dict(),
        }
        if include_vectors:
            enc = _encode_vec_b64_fp16 if compact_fp16 else (lambda a: [round(float(x), 5) for x in a])
            out["vectorEncoding"] = "fp16_b64" if compact_fp16 else "float32_list"
            out["dims"] = {
                "fused": int(len(self.fused_vec)),
                "cf": int(len(self.cf_vec)),
                "legacy576": int(len(self.legacy576_vec)),
                "semantic": int(len(self.sem_centered)),
                "edlae": int(len(self.edlae_centered)),
                "multvae": int(len(self.multvae_centered)),
                "als": int(len(self.als_centered)),
            }
            out["vectors"] = {
                "fused": enc(self.fused_vec),
                "cf": enc(self.cf_vec),
                "legacy576": enc(self.legacy576_vec),
                "semantic": enc(self.sem_centered),
                "semanticRaw": enc(self.sem_raw),
                "semanticRecent": enc(self.sem_recent),
                "edlae": enc(self.edlae_centered),
                "edlaeRaw": enc(self.edlae_raw),
                "multvae": enc(self.multvae_centered),
                "als": enc(self.als_centered),
                "clusters": [enc(c) for c in self.cluster_vectors],
                "clusterWeights": [round(float(w), 5) for w in self.cluster_weights],
            }
        if include_incremental_state:
            enc = _encode_vec_b64_fp16 if compact_fp16 else (lambda a: [round(float(x), 5) for x in a])
            out["incrementalState"] = {
                "items": self.subject_rows,
                "edlaeRawSum": enc(self.edlae_raw_sum),
                "semLongSum": enc(self.sem_long_sum),
            }
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "UserTasteProfile":
        if not isinstance(data, dict) or int(data.get("profileSchemaVersion", 0)) != USER_SIM_SCHEMA_VERSION:
            raise ValueError("Unsupported or missing profileSchemaVersion")
        summ = data.get("summary") or {}
        dims = data.get("dims") or {}
        vecs = data.get("vectors") or {}
        inc = data.get("incrementalState") or {}

        d_sem = int(dims.get("semantic", DIMENSION))
        d_ed = int(dims.get("edlae", 192))
        d_mv = int(dims.get("multvae", 256))
        d_als = int(dims.get("als", 128))
        d_fused = int(dims.get("fused", d_sem + d_ed + d_mv + d_als))
        d_cf = int(dims.get("cf", d_ed + d_mv + d_als))
        d_leg = int(dims.get("legacy576", d_ed + d_als + d_sem))

        c_raw = vecs.get("clusters") or []
        c_vecs = (
            np.stack([_decode_vec(c, d_sem) for c in c_raw], axis=0).astype(np.float32)
            if c_raw
            else np.zeros((0, d_sem), dtype=np.float32)
        )
        c_w = np.asarray(vecs.get("clusterWeights") or [], dtype=np.float32)

        return cls(
            model_version=str(data.get("modelVersion", "")),
            catalog_vector_version=int(data.get("catalogVectorVersion", 0)),
            calibration_version=str(data.get("calibrationVersion", "")),
            profile_algo_version=str(data.get("profileAlgoVersion", USER_SIM_ALGO_VERSION)),
            profile_schema_version=int(data.get("profileSchemaVersion", USER_SIM_SCHEMA_VERSION)),
            created_at_utc=str(data.get("createdAtUtc", "")),
            updated_at_utc=str(data.get("updatedAtUtc", "")),
            input_mode=str(summ.get("inputMode", "rich_history")),
            has_ratings=bool(summ.get("hasRatings", False)),
            has_statuses=bool(summ.get("hasStatuses", False)),
            has_timestamps=bool(summ.get("hasTimestamps", False)),
            has_negatives=bool(summ.get("hasNegatives", False)),
            matched_count=int(summ.get("matchedAnimeCount", 0)),
            positive_count=int(summ.get("positiveCount", 0)),
            negative_count=int(summ.get("negativeCount", 0)),
            rated_count=int(summ.get("ratedCount", 0)),
            warm_count=int(summ.get("warmCollaborativeCount", 0)),
            warm_coverage=float(summ.get("warmCoverage", 0.0)),
            unmapped_or_nsfw_ignored=int(summ.get("unmappedOrNsfwIgnored", 0)),
            truncated_by_input_cap=bool(summ.get("truncatedByInputCap", False)),
            activity_tier=str(summ.get("activityTier", "cold")),
            niche_score=float(summ.get("nicheScore", 1.0)),
            diversity_score=float(summ.get("diversityScore", 0.0)),
            drift_score=float(summ.get("driftScore", 0.0)),
            recent_strength=float(summ.get("recentStrength", 0.0)),
            status_breakdown=dict(summ.get("statusBreakdown") or {}),
            top_tags=list(summ.get("topTags") or []),
            top_creators=list(summ.get("topCreators") or []),
            anchor_subjects=list(summ.get("anchorSubjects") or []),
            fused_vec=_decode_vec(vecs["fused"], d_fused) if "fused" in vecs else np.zeros(d_fused, dtype=np.float32),
            cf_vec=_decode_vec(vecs["cf"], d_cf) if "cf" in vecs else np.zeros(d_cf, dtype=np.float32),
            legacy576_vec=_decode_vec(vecs["legacy576"], d_leg) if "legacy576" in vecs else np.zeros(d_leg, dtype=np.float32),
            sem_centered=_decode_vec(vecs["semantic"], d_sem) if "semantic" in vecs else np.zeros(d_sem, dtype=np.float32),
            sem_raw=_decode_vec(vecs["semanticRaw"], d_sem) if "semanticRaw" in vecs else np.zeros(d_sem, dtype=np.float32),
            sem_recent=_decode_vec(vecs["semanticRecent"], d_sem) if "semanticRecent" in vecs else np.zeros(d_sem, dtype=np.float32),
            edlae_centered=_decode_vec(vecs["edlae"], d_ed) if "edlae" in vecs else np.zeros(d_ed, dtype=np.float32),
            edlae_raw=_decode_vec(vecs["edlaeRaw"], d_ed) if "edlaeRaw" in vecs else np.zeros(d_ed, dtype=np.float32),
            multvae_centered=_decode_vec(vecs["multvae"], d_mv) if "multvae" in vecs else np.zeros(d_mv, dtype=np.float32),
            als_centered=_decode_vec(vecs["als"], d_als) if "als" in vecs else np.zeros(d_als, dtype=np.float32),
            cluster_vectors=c_vecs,
            cluster_weights=c_w,
            effective_weights=dict(summ.get("effectiveWeights") or {}),
            subject_rows=[list(r) for r in (inc.get("items") or [])],
            edlae_raw_sum=_decode_vec(inc["edlaeRawSum"], d_ed) if "edlaeRawSum" in inc else np.zeros(d_ed, dtype=np.float32),
            sem_long_sum=_decode_vec(inc["semLongSum"], d_sem) if "semLongSum" in inc else np.zeros(d_sem, dtype=np.float32),
        )


class UserSimilarityEngine:
    """Pure-NumPy/SciPy User Interest Profile, Similarity, Retrieval & Explanation Engine."""

    def __init__(
        self,
        serving_engine: Core30ServingEngine,
        calibration_path: Optional[Path] = None,
    ):
        t0 = time.perf_counter()
        self.engine = serving_engine
        self.catalog = serving_engine.catalog
        self.n_items = serving_engine.n_items
        self.cfg = dict(FROZEN_USER_SIM_DEFAULTS)

        # Smooth item IDF for niche scoring, EDLAE hub attenuation, and shared-favorite salience
        pop = np.maximum(1.0, self.catalog.rating_totals.astype(np.float64))
        self.item_idf = (np.log((pop.max() + 50.0) / (pop + 50.0)) + 0.5).astype(np.float32)
        non_nsfw_mean = float(np.mean(self.item_idf[self.catalog.non_nsfw_mask])) if np.any(self.catalog.non_nsfw_mask) else 1.0
        self.item_idf /= max(non_nsfw_mean, 1e-12)
        self.niche_idf_threshold = float(np.percentile(self.item_idf[self.catalog.non_nsfw_mask], 65)) if np.any(self.catalog.non_nsfw_mask) else 1.1

        # Compact 256 x r Ridge bridge mapping EmbeddingGemma -> EDLAE U space (only ~192 KB RAM!)
        warm = serving_engine.ed_active
        r_ed = serving_engine.ed_lr_U.shape[1]
        if len(warm) >= 4:
            C_w = self.catalog.vectors[warm].astype(np.float64)
            U_w = serving_engine.ed_lr_U.astype(np.float64)
            w_s = np.log1p(serving_engine.item_train_counts[warm].astype(np.float64))
            w_s /= float(w_s.mean() + 1e-12)
            Cw = C_w * w_s[:, None]
            self.ed_U_bridge_W = np.linalg.solve(
                Cw.T @ Cw + 30.0 * np.eye(DIMENSION), Cw.T @ U_w
            ).astype(np.float32)
        else:
            self.ed_U_bridge_W = np.zeros((DIMENSION, r_ed), dtype=np.float32)

        # Load pack-specific calibration if present; otherwise estimate deterministic zero-PII centering means!
        self.pop_means: Dict[str, np.ndarray] = {}
        self.calibration_source: str = "startup_zero_pii_prior"
        loaded_cal = self._try_load_calibration(calibration_path)
        if not loaded_cal:
            self.pop_means = self._estimate_zero_pii_centering_means()

        self.init_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    @property
    def model_version(self) -> str:
        return str(self.engine.manifest.get("model_version", ""))

    @property
    def catalog_vector_version(self) -> int:
        return int(self.catalog.vector_version)

    @property
    def calibration_version(self) -> str:
        return str(self.cfg["calibration"]["version"])

    def _try_load_calibration(self, explicit_path: Optional[Path]) -> bool:
        candidates = []
        if explicit_path is not None:
            candidates.append(Path(explicit_path))
        candidates.append(self.engine.pack_dir / "user_similarity_calibration.json")
        pkg_data = Path(__file__).resolve().parent / "data" / f"user_similarity_calibration_{self.model_version}.json"
        candidates.append(pkg_data)
        repo_cfg = Path(__file__).resolve().parent.parent / "configs" / f"user_similarity_calibration_{self.model_version}.json"
        candidates.append(repo_cfg)
        for p in candidates:
            if not p.exists():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if data.get("model_version") and data["model_version"] != self.model_version:
                    continue
                means = data.get("pop_means") or {}
                r_ed = self.engine.ed_lr_U.shape[1]
                d_mv = self.engine.mv_enc_mu_b.shape[0]
                d_als = self.engine.als_factors
                parsed = {
                    "sem": np.asarray(means["sem"], dtype=np.float32),
                    "edlae_idf": np.asarray(means["edlae_idf"], dtype=np.float32),
                    "multvae": np.asarray(means["multvae"], dtype=np.float32),
                    "als": np.asarray(means["als"], dtype=np.float32),
                }
                if (
                    len(parsed["sem"]) == DIMENSION
                    and len(parsed["edlae_idf"]) == r_ed
                    and len(parsed["multvae"]) == d_mv
                    and len(parsed["als"]) == d_als
                ):
                    self.pop_means = parsed
                    if isinstance(data.get("calibration"), dict):
                        self.cfg["calibration"] = {**self.cfg["calibration"], **data["calibration"]}
                    self.calibration_source = f"file:{p.name}"
                    return True
            except Exception:
                continue
        return False

    def _estimate_zero_pii_centering_means(self) -> Dict[str, np.ndarray]:
        """Deterministic, zero-PII population mean estimation directly from model pack & item counts (<45 ms)."""
        rng = np.random.default_rng(SEED + 2026)
        counts = self.engine.item_train_counts.astype(np.float64)
        counts = np.where(self.catalog.non_nsfw_mask, counts, 0.0)
        if counts.sum() <= 0:
            counts = np.where(self.catalog.non_nsfw_mask, np.maximum(1.0, self.catalog.rating_totals.astype(np.float64)), 0.0)
        nz = np.flatnonzero(counts > 0)
        if len(nz) < 4:
            return {
                "sem": np.zeros(DIMENSION, dtype=np.float32),
                "edlae_idf": np.zeros(self.engine.ed_lr_U.shape[1], dtype=np.float32),
                "multvae": np.zeros(self.engine.mv_enc_mu_b.shape[0], dtype=np.float32),
                "als": np.zeros(self.engine.als_factors, dtype=np.float32),
            }
        # Mild temperature softening (p^0.85) mirrors real multi-cluster user sampling diversity
        p_nz = np.power(counts[nz], 0.85)
        p_nz /= p_nz.sum()

        n_syn = 64
        sems, eds, mvs, alss = [], [], [], []
        for _ in range(n_syn):
            sz = min(len(nz), int(rng.choice([12, 25, 50, 90, 140])))
            picks = rng.choice(nz, size=sz, replace=False, p=p_nz)
            hist = [(int(i), STATUS_COLLECT, 0.0) for i in picks]
            # Fast linear semantic centroid (skips k-means clustering for sub-40ms startup!)
            s_v = _l2(self.catalog.vectors[picks].sum(axis=0).astype(np.float32))
            e_v = _l2(self._encode_edlae_raw(hist, idf_power=self.cfg["edlae_idf_power"], use_bridge=True))
            m_v = _l2(self._encode_multvae_raw(hist))
            a_v = _l2(self._encode_als_raw(hist, use_bridged=True))
            sems.append(s_v)
            eds.append(e_v)
            mvs.append(m_v)
            alss.append(a_v)

        # Damping factors calibrated empirically against real 1,121-user population mean norms
        return {
            "sem": (0.88 * np.mean(sems, axis=0)).astype(np.float32),
            "edlae_idf": (0.68 * np.mean(eds, axis=0)).astype(np.float32),
            "multvae": (0.85 * np.mean(mvs, axis=0)).astype(np.float32),
            "als": (0.65 * np.mean(alss, axis=0)).astype(np.float32),
        }

    # ---- Encoder-Only Pure-NumPy Primitives ----

    def _encode_edlae_raw(
        self,
        history: List[Tuple[int, int, float]],
        idf_power: float = 0.35,
        use_bridge: bool = True,
    ) -> np.ndarray:
        eng = self.engine
        neg_pen = float(eng.cfg.get("edlae_neg_penalty", 0.20))
        idxs, w = build_user_vector(self.n_items, history, mode="weighted")
        z = np.zeros(eng.ed_lr_U.shape[1], dtype=np.float32)
        if len(idxs) > 0:
            if idf_power > 0:
                w = (w * np.power(self.item_idf[idxs], idf_power)).astype(np.float32)
            a_pos = eng.ed_g2a[idxs]
            m_pos = a_pos >= 0
            if np.any(m_pos):
                z += w[m_pos] @ eng.ed_lr_U[a_pos[m_pos]]
            if use_bridge and np.any(~m_pos):
                cold_vecs = self.catalog.vectors[idxs[~m_pos]]
                cold_u = cold_vecs @ self.ed_U_bridge_W
                z += float(self.cfg["edlae_bridge_scale"]) * (w[~m_pos] @ cold_u)
        if neg_pen > 0:
            neg_idx = build_negative_indices(history, self.n_items)
            if len(neg_idx) > 0:
                a_neg = eng.ed_g2a[neg_idx]
                m_neg = a_neg >= 0
                if np.any(m_neg):
                    z -= neg_pen * eng.ed_lr_U[a_neg[m_neg]].sum(axis=0)
        return z

    def _encode_multvae_raw(self, history: List[Tuple[int, int, float]]) -> np.ndarray:
        eng = self.engine
        idxs, w = build_user_vector(self.n_items, history, mode="weighted")
        h = eng.mv_enc_pos_b.copy()
        has_signal = False
        if len(idxs) > 0:
            a_pos = eng.mv_g2a[idxs]
            m_pos = a_pos >= 0
            if np.any(m_pos):
                wp = w[m_pos]
                wnorm = float(np.linalg.norm(wp))
                if wnorm > 1e-12:
                    h += (wp / wnorm) @ eng.mv_enc_pos_w[a_pos[m_pos]]
                    has_signal = True
        if eng.mv_use_neg:
            neg_idx = build_negative_indices(history, self.n_items)
            if len(neg_idx) > 0:
                a_neg = eng.mv_g2a[neg_idx]
                m_neg = a_neg >= 0
                if np.any(m_neg):
                    cnt = int(m_neg.sum())
                    h += (1.0 / math.sqrt(cnt)) * eng.mv_enc_neg_w[a_neg[m_neg]].sum(axis=0)
                    has_signal = True
        if not has_signal:
            return np.zeros(eng.mv_enc_mu_b.shape[0], dtype=np.float32)
        mean = h.mean()
        var = ((h - mean) ** 2).mean()
        h_ln = ((h - mean) / math.sqrt(float(var) + 1e-5)) * eng.mv_ln1_w + eng.mv_ln1_b
        h_act = h_ln / (1.0 + np.exp(-np.clip(h_ln, -30.0, 30.0)))
        return (h_act @ eng.mv_enc_mu_w + eng.mv_enc_mu_b).astype(np.float32)

    def _encode_als_raw(self, history: List[Tuple[int, int, float]], use_bridged: bool = True) -> np.ndarray:
        eng = self.engine
        idxs, vals = build_user_vector(self.n_items, history, mode="weighted")
        if len(idxs) == 0:
            return np.zeros(eng.als_factors, dtype=np.float32)
        Y_mat = eng.als_Y_bridged if use_bridged else eng.als_Y
        Y_u = Y_mat[idxs]
        cm1 = (
            (eng.als_alpha * np.log1p(vals * 2.0)).astype(np.float32)
            if eng.als_log_conf
            else (eng.als_alpha * vals).astype(np.float32)
        )
        c = cm1 + 1.0
        reg_u = eng.als_reg * (float(len(idxs)) ** eng.als_deg_pow)
        A = eng.als_YtY + (Y_u.T * cm1[None, :]) @ Y_u + np.eye(eng.als_factors, dtype=np.float32) * reg_u
        b = (Y_u * c[:, None]).sum(axis=0)
        return np.linalg.solve(A.astype(np.float64), b.astype(np.float64)).astype(np.float32)

    # ---- Profile Construction & Incremental Updates ----

    def build_profile(
        self,
        collections: Optional[Sequence[dict]] = None,
        subject_ids: Optional[Sequence[int]] = None,
        now_ts: Optional[float] = None,
        created_at_utc: Optional[str] = None,
    ) -> UserTasteProfile:
        """Build a unified versioned UserTasteProfile from either sparse IDs or rich collections."""
        norm = normalize_user_records(self.catalog, collections=collections, subject_ids=subject_ids)
        return self._build_from_normalized(norm, now_ts=now_ts, created_at_utc=created_at_utc)

    def _build_from_normalized(
        self,
        norm: NormalizedUserRecords,
        now_ts: Optional[float] = None,
        created_at_utc: Optional[str] = None,
    ) -> UserTasteProfile:
        eng = self.engine
        cat = self.catalog
        eff_now = float(now_ts) if now_ts is not None else time.time()
        ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        history = [(idx, st, rt) for idx, st, rt, _ in norm.records]
        timestamps = [ts for _, _, _, ts in norm.records] if norm.has_timestamps else None

        c23: Core23Profile = eng.core23.build_profile(history, timestamps=timestamps, now_ts=eff_now)
        u_ed_raw_sum = self._encode_edlae_raw(history, idf_power=self.cfg["edlae_idf_power"], use_bridge=True)
        u_ed_legacy = self._encode_edlae_raw(history, idf_power=0.0, use_bridge=False)
        u_mv_raw = self._encode_multvae_raw(history)
        u_als_raw = self._encode_als_raw(history, use_bridged=True)

        sem_raw = _l2(c23.user_vector)
        sem_recent = _l2(c23.short_term)
        ed_raw = _l2(u_ed_raw_sum)
        mv_raw = _l2(u_mv_raw)
        als_raw = _l2(u_als_raw)

        sem_c = _center_l2(sem_raw, self.pop_means["sem"])
        ed_c = _center_l2(ed_raw, self.pop_means["edlae_idf"])
        mv_c = _center_l2(mv_raw, self.pop_means["multvae"])
        als_c = _center_l2(als_raw, self.pop_means["als"])

        pos_idxs, pos_ws = build_user_vector(self.n_items, history, mode="weighted")
        neg_idxs = build_negative_indices(history, self.n_items)
        n_pos = int(len(pos_idxs))
        n_warm = int((eng.ed_g2a[pos_idxs] >= 0).sum()) if n_pos > 0 else 0
        warm_cov = n_warm / max(1, n_pos)
        rated_count = sum(1 for _, _, rt, _ in norm.records if rt > 0)

        # Adaptive warm-coverage fusion weights
        bw = self.cfg["weights"]
        knee = float(self.cfg["warm_coverage_knee"])
        ceil_s = float(self.cfg["cold_semantic_ceiling"])
        cf_rel = min(1.0, max(0.0, warm_cov / max(1e-6, knee)))
        ws = float(bw["semantic"]) + (ceil_s - float(bw["semantic"])) * (1.0 - cf_rel)
        cf_tot = max(1e-6, 1.0 - ws)
        cf_base = float(bw["edlae"]) + float(bw["multvae"]) + float(bw["als"])
        we = cf_tot * (float(bw["edlae"]) / cf_base) if float(np.linalg.norm(ed_c)) > 1e-6 else 0.0
        wm = cf_tot * (float(bw["multvae"]) / cf_base) if float(np.linalg.norm(mv_c)) > 1e-6 else 0.0
        wa = cf_tot * (float(bw["als"]) / cf_base) if float(np.linalg.norm(als_c)) > 1e-6 else 0.0
        if float(np.linalg.norm(sem_c)) <= 1e-6:
            ws = 0.0
        w_sum = max(1e-6, ws + we + wm + wa)
        ws /= w_sum; we /= w_sum; wm /= w_sum; wa /= w_sum

        fused_vec = _l2(
            np.concatenate([
                math.sqrt(ws) * sem_c,
                math.sqrt(we) * ed_c,
                math.sqrt(wm) * mv_c,
                math.sqrt(wa) * als_c,
            ])
        )

        # Pure 3-way CF centered vector
        cfw = self.cfg["cf_only_weights"]
        c_we = float(cfw["edlae"]) if float(np.linalg.norm(ed_c)) > 1e-6 else 0.0
        c_wm = float(cfw["multvae"]) if float(np.linalg.norm(mv_c)) > 1e-6 else 0.0
        c_wa = float(cfw["als"]) if float(np.linalg.norm(als_c)) > 1e-6 else 0.0
        c_sum = max(1e-6, c_we + c_wm + c_wa)
        cf_vec = _l2(
            np.concatenate([
                math.sqrt(c_we / c_sum) * ed_c,
                math.sqrt(c_wm / c_sum) * mv_c,
                math.sqrt(c_wa / c_sum) * als_c,
            ])
        )

        # Exact reproduction of legacy 576D stub for direct A/B comparison
        legacy576 = _l2(
            np.concatenate([
                0.40 * _l2(u_ed_legacy),
                0.25 * als_raw,
                0.35 * sem_raw,
            ])
        )

        # Cohort diagnostics: niche score, semantic dispersion (diversity), preference drift
        if n_pos >= 2:
            p_vecs = cat.vectors[pos_idxs[:250]]
            cent = _l2(p_vecs.mean(axis=0))
            div_score = float(1.0 - np.mean(p_vecs @ cent))
            niche_score = float(np.mean(self.item_idf[pos_idxs]))
        else:
            div_score = 0.0
            niche_score = float(self.item_idf[pos_idxs[0]]) if n_pos == 1 else 1.0

        drift_score = 0.0
        if norm.has_timestamps and n_pos >= 12:
            pos_chron = [idx for idx, st, rt, _ in norm.records if st in (2, 3) and (rt == 0 or rt >= 7)]
            if len(pos_chron) >= 12:
                cut = int(len(pos_chron) * 0.75)
                v_early = _l2(cat.vectors[pos_chron[:cut]].mean(axis=0))
                v_late = _l2(cat.vectors[pos_chron[cut:]].mean(axis=0))
                drift_score = max(0.0, 1.0 - float(np.dot(v_early, v_late)))

        n_m = len(norm.records)
        if n_m <= 19:
            tier = "light"
        elif n_m <= 99:
            tier = "medium"
        elif n_m <= 299:
            tier = "heavy"
        else:
            tier = "ultra_heavy"

        # Top tags, creators, and signature anchor subjects (IDF-boosted salience!)
        top_tags = [
            t for t, w in sorted(c23.tag_affinity.items(), key=lambda kv: -kv[1])
            if w > 0 and t in eng.core23.tag_to_items
        ][:10]
        top_creators = [
            c for c, w in sorted(c23.creator_affinity.items(), key=lambda kv: -kv[1])
            if w > 0.25
        ][:6]

        anchors: List[dict] = []
        if n_pos > 0:
            rec_meta = {idx: (st, rt) for idx, st, rt, _ in norm.records}
            sal = pos_ws * np.power(self.item_idf[pos_idxs], 0.45)
            top_p = np.argsort(-sal)[:12]
            for tp in top_p:
                g_i = int(pos_idxs[tp])
                sub = cat.subjects[g_i]
                st_i, rt_i = rec_meta.get(g_i, (STATUS_COLLECT, 0.0))
                anchors.append({
                    "subjectId": sub.subject_id,
                    "title": sub.display_title,
                    "status": st_i,
                    "rating": round(float(rt_i), 1),
                    "salience": round(float(sal[tp]), 3),
                    "isNiche": bool(self.item_idf[g_i] >= self.niche_idf_threshold),
                })

        # Linear semantic sum accumulator for incremental fast-path diagnostics
        sem_long_sum = (pos_ws[:, None] * cat.vectors[pos_idxs]).sum(axis=0).astype(np.float32) if n_pos > 0 else np.zeros(DIMENSION, dtype=np.float32)

        return UserTasteProfile(
            model_version=self.model_version,
            catalog_vector_version=self.catalog_vector_version,
            calibration_version=self.calibration_version,
            created_at_utc=created_at_utc or ts_utc,
            updated_at_utc=ts_utc,
            input_mode=norm.input_mode,
            has_ratings=norm.has_ratings,
            has_statuses=norm.has_statuses,
            has_timestamps=norm.has_timestamps,
            has_negatives=norm.has_negatives,
            matched_count=n_m,
            positive_count=n_pos,
            negative_count=int(len(neg_idxs)),
            rated_count=rated_count,
            warm_count=n_warm,
            warm_coverage=float(warm_cov),
            unmapped_or_nsfw_ignored=norm.unmapped_or_nsfw_ignored,
            truncated_by_input_cap=norm.truncated_by_input_cap,
            activity_tier=tier,
            niche_score=niche_score,
            diversity_score=div_score,
            drift_score=drift_score,
            recent_strength=float(c23.recent_strength),
            status_breakdown=norm.status_breakdown,
            top_tags=top_tags,
            top_creators=top_creators,
            anchor_subjects=anchors,
            fused_vec=fused_vec,
            cf_vec=cf_vec,
            legacy576_vec=legacy576,
            sem_centered=sem_c,
            sem_raw=sem_raw,
            sem_recent=sem_recent,
            edlae_centered=ed_c,
            edlae_raw=ed_raw,
            multvae_centered=mv_c,
            als_centered=als_c,
            cluster_vectors=c23.cluster_vectors.astype(np.float32),
            cluster_weights=c23.cluster_weights.astype(np.float32),
            effective_weights={
                "semantic": round(ws, 4),
                "edlae": round(we, 4),
                "multvae": round(wm, 4),
                "als": round(wa, 4),
            },
            subject_rows=norm.subject_rows,
            edlae_raw_sum=u_ed_raw_sum.astype(np.float32),
            sem_long_sum=sem_long_sum,
        )

    def check_profile_version(self, profile: UserTasteProfile) -> dict:
        same_model = profile.model_version == self.model_version
        same_cat = profile.catalog_vector_version == self.catalog_vector_version
        same_algo = profile.profile_algo_version == USER_SIM_ALGO_VERSION
        same_cal = profile.calibration_version == self.calibration_version
        has_ledger = len(profile.subject_rows) > 0
        if same_model and same_cat and same_algo and same_cal:
            status = "exact_match"
        elif same_model and same_algo:
            status = "catalog_drifted_compatible"
        else:
            status = "model_version_mismatch"
        return {
            "status": status,
            "compatibleForDirectCompare": same_model and same_algo,
            "canAutoRebuildFromLedger": has_ledger,
            "profileModelVersion": profile.model_version,
            "activeModelVersion": self.model_version,
            "profileCatalogVersion": profile.catalog_vector_version,
            "activeCatalogVersion": self.catalog_vector_version,
            "profileAlgoVersion": profile.profile_algo_version,
            "activeAlgoVersion": USER_SIM_ALGO_VERSION,
        }

    def update_profile(
        self,
        profile: UserTasteProfile,
        upsert: Optional[Sequence[dict]] = None,
        upsert_subject_ids: Optional[Sequence[int]] = None,
        remove_subject_ids: Optional[Sequence[int]] = None,
        now_ts: Optional[float] = None,
    ) -> Tuple[UserTasteProfile, dict]:
        """Incrementally update an existing UserTasteProfile via upsert/remove deltas.

        Maintains exact parity with full rebuild across all 4 models (EmbeddingGemma, EDLAE,
        Mult-VAE++, ALS++) and seamlessly upgrades stale model/catalog versions when ledger
        items are present.
        """
        t0 = time.perf_counter()
        ver_before = self.check_profile_version(profile)
        if not profile.subject_rows and profile.matched_count > 0:
            raise ValueError("Profile does not carry incrementalState.items required for exact update")

        # Rebuild mutable collection map from existing ledger
        ledger: Dict[int, dict] = {}
        for row in profile.subject_rows:
            if len(row) >= 4:
                sid = int(row[0])
                ledger[sid] = {
                    "subjectId": sid,
                    "status": int(row[1]),
                    "rating": float(row[2]),
                    "updatedAt": float(row[3]),
                }

        removed_cnt = 0
        if remove_subject_ids:
            for rsid in remove_subject_ids:
                try:
                    sid = int(rsid)
                except (TypeError, ValueError):
                    continue
                if sid in ledger:
                    del ledger[sid]
                    removed_cnt += 1

        upserted_cnt = 0
        if upsert_subject_ids:
            for usid in upsert_subject_ids:
                try:
                    sid = int(usid)
                except (TypeError, ValueError):
                    continue
                ledger[sid] = {"subjectId": sid, "status": STATUS_COLLECT, "rating": 0.0, "updatedAt": 0.0}
                upserted_cnt += 1

        if upsert:
            for it in upsert:
                if isinstance(it, (list, tuple)) and len(it) >= 1:
                    try:
                        sid = int(it[0])
                    except (TypeError, ValueError):
                        continue
                    if sid <= 0:
                        continue
                    prev = ledger.get(sid, {})
                    ledger[sid] = {
                        "subjectId": sid,
                        "status": it[1] if len(it) >= 2 and it[1] is not None else prev.get("status", STATUS_COLLECT),
                        "rating": it[2] if len(it) >= 3 and it[2] is not None else prev.get("rating", 0.0),
                        "updatedAt": it[3] if len(it) >= 4 and it[3] is not None else prev.get("updatedAt", 0.0),
                    }
                    upserted_cnt += 1
                    continue
                if not isinstance(it, dict) or it.get("private") is True or it.get("isPrivate") is True:
                    continue
                try:
                    sid = int(it.get("subjectId") or it.get("subject_id") or 0)
                except (TypeError, ValueError):
                    continue
                if sid <= 0:
                    continue
                prev = ledger.get(sid, {})
                ledger[sid] = {
                    "subjectId": sid,
                    "status": it.get("status", it.get("type", prev.get("status", STATUS_COLLECT))),
                    "rating": it.get("rating", it.get("rate", prev.get("rating", 0.0))),
                    "updatedAt": it.get("interestAt", it.get("updatedAt", it.get("updated_at", prev.get("updatedAt", 0.0)))),
                }
                upserted_cnt += 1

        # Preserve sparse_ids mode if the profile was sparse and no rich fields were added
        if (
            profile.input_mode == "sparse_ids"
            and not upsert
            and all(v["status"] == STATUS_COLLECT and v["rating"] == 0.0 and v["updatedAt"] == 0.0 for v in ledger.values())
        ):
            updated = self.build_profile(
                subject_ids=list(ledger.keys()),
                now_ts=now_ts,
                created_at_utc=profile.created_at_utc,
            )
        else:
            updated = self.build_profile(
                collections=list(ledger.values()),
                now_ts=now_ts,
                created_at_utc=profile.created_at_utc,
            )

        delta_cos = float(np.dot(profile.fused_vec, updated.fused_vec)) if len(profile.fused_vec) == len(updated.fused_vec) else 0.0
        return updated, {
            "upsertedCount": upserted_cnt,
            "removedCount": removed_cnt,
            "previousMatchedCount": profile.matched_count,
            "newMatchedCount": updated.matched_count,
            "profileDriftCosine": round(delta_cos, 5),
            "rebuiltForVersionUpgrade": ver_before["status"] != "exact_match",
            "versionCheckBefore": ver_before,
            "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # ---- Calibration, Low-Sample Shrinkage, Pairwise Similarity & Explanation ----

    @staticmethod
    def low_sample_shrinkage_factor(min_matched_count: int, tau: float = LOW_SAMPLE_SHRINKAGE_TAU) -> float:
        """Empirical Bayes variance shrinkage factor sqrt(n / (n + tau)) suppressing 1-5 item false-high spikes."""
        n = max(0, int(min_matched_count))
        if n <= 0:
            return 0.0
        return math.sqrt(float(n) / (float(n) + float(tau)))

    def calibrate_score(
        self,
        raw_sim: float,
        mode: str = "hybrid",
        min_matched_count: Optional[int] = None,
    ) -> Tuple[float, float, float, float, float]:
        """Map raw similarity to (calibrated_score_0_100, match_probability, percentile, calibrated_cosine, shrinkage_factor).

        Calibration target:
            Balanced logistic posterior P(same-taste equivalence | s) = sigmoid(a * s_eff + b)
            fitted on 1:1 balanced same-user series-disjoint splits vs random distinct-user pairs.
            When `min_matched_count` is provided, applies Empirical Bayes shrinkage
            `s_eff = raw_sim * sqrt(n / (n + 6))` toward the random-pair baseline (`0.0`)
            so ultra-light users (1-5 items) do not trigger false 95%+ matches.
        """
        cal = self.cfg["calibration"]
        shrink = (
            self.low_sample_shrinkage_factor(min_matched_count)
            if min_matched_count is not None
            else 1.0
        )
        if mode == "legacy576":
            prob = max(0.0, min(1.0, (float(raw_sim) + 1.0) / 2.0))
            return round(prob * 100.0, 1), round(prob, 4), round(prob * 100.0, 1), round(float(raw_sim), 4), 1.0

        eff_sim = float(raw_sim) * shrink
        a = float(cal["slope_a"])
        b = float(cal["intercept_b"])
        if mode in ("semantic", "edlae"):
            a *= 0.72
            b *= 0.85
        elif mode in ("multvae", "als"):
            a *= 0.88
            b *= 0.92
        z = max(-30.0, min(30.0, a * eff_sim + b))
        prob = 1.0 / (1.0 + math.exp(-z))
        pct = _estimate_percentile(eff_sim, cal.get("neg_quantiles", {}))
        return round(prob * 100.0, 1), round(prob, 4), pct, round(eff_sim, 4), round(shrink, 4)

    def _pair_confidence_and_reliability(
        self,
        pa: UserTasteProfile,
        pb: UserTasteProfile,
        va: dict,
        vb: dict,
        semantic_fallback_used: bool = False,
    ) -> Tuple[float, str, List[str]]:
        min_n = min(pa.matched_count, pb.matched_count)
        min_warm = min(pa.warm_coverage, pb.warm_coverage)
        size_c = min(1.0, math.log1p(min_n) / math.log1p(45.0))
        cov_c = 0.55 + 0.45 * min_warm
        rich_c = 1.0 if (pa.input_mode == "rich_history" and pb.input_mode == "rich_history") else (
            0.92 if (pa.input_mode == "rich_history" or pb.input_mode == "rich_history") else 0.86
        )
        ver_c = 0.75 if semantic_fallback_used else 1.0
        conf = round(max(0.10, min(1.0, size_c * cov_c * rich_c * ver_c)), 3)

        warnings: List[str] = []
        if min_n < 3:
            warnings.append("VERY_LOW_SAMPLE_SIZE")
        elif min_n < 8:
            warnings.append("LOW_SAMPLE_SIZE")
        if min_warm < 0.40:
            warnings.append("LOW_WARM_COVERAGE")
        if pa.input_mode == "sparse_ids" or pb.input_mode == "sparse_ids":
            warnings.append("SPARSE_INPUT_MODE")
        if va["status"] == "catalog_drifted_compatible" or vb["status"] == "catalog_drifted_compatible":
            warnings.append("CROSS_CATALOG_VERSION")
        if semantic_fallback_used:
            warnings.append("MODEL_VERSION_MISMATCH_SEMANTIC_FALLBACK")

        if min_n < 3:
            rel = "very_low"
        elif min_n < 8 or semantic_fallback_used or conf < 0.45:
            rel = "low"
        elif min_n < 20 or conf < 0.72:
            rel = "medium"
        else:
            rel = "high"
        return conf, rel, warnings

    def _multi_cluster_sim(self, pa: UserTasteProfile, pb: UserTasteProfile) -> Optional[float]:
        if len(pa.cluster_vectors) == 0 or len(pb.cluster_vectors) == 0:
            return None
        S = pa.cluster_vectors @ pb.cluster_vectors.T
        a2b = float(np.dot(pa.cluster_weights, S.max(axis=1)))
        b2a = float(np.dot(pb.cluster_weights, S.max(axis=0)))
        return 0.5 * (a2b + b2a)

    def _records_map(self, profile: UserTasteProfile) -> Dict[int, Tuple[int, float, float]]:
        out: Dict[int, Tuple[int, float, float]] = {}
        for row in profile.subject_rows:
            if len(row) >= 4:
                idx = self.catalog.id_to_idx.get(int(row[0]), -1)
                if idx >= 0 and not self.catalog.subjects[idx].nsfw:
                    out[idx] = (int(row[1]), float(row[2]), float(row[3]))
        return out

    def compare_profiles(
        self,
        profile_a: UserTasteProfile,
        profile_b: UserTasteProfile,
        mode: str = "hybrid",
        include_explanation: bool = True,
        allow_semantic_fallback_on_version_mismatch: bool = False,
        cover_lookup=None,
    ) -> dict:
        """Compare two UserTasteProfiles across all 4 representations + calibrated score + reliability + explanation."""
        t0 = time.perf_counter()
        m = (mode or "hybrid").lower().strip()
        if m not in USER_SIM_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {USER_SIM_MODES}")

        # Strict version compatibility enforcement:
        # Collaborative latent spaces (EDLAE/MultVAE++/ALS++) are only defined up to orthogonal rotation
        # across retrains; never silently dot-product mismatched collaborative model versions!
        va = self.check_profile_version(profile_a)
        vb = self.check_profile_version(profile_b)
        rebuilt_a = rebuilt_b = False
        if not va["compatibleForDirectCompare"] and va["canAutoRebuildFromLedger"]:
            profile_a, _ = self.update_profile(profile_a)
            va = self.check_profile_version(profile_a)
            rebuilt_a = True
        if not vb["compatibleForDirectCompare"] and vb["canAutoRebuildFromLedger"]:
            profile_b, _ = self.update_profile(profile_b)
            vb = self.check_profile_version(profile_b)
            rebuilt_b = True

        semantic_fallback_used = False
        incompatible_cf = (not va["compatibleForDirectCompare"]) or (not vb["compatibleForDirectCompare"])
        if incompatible_cf and m != "semantic":
            if allow_semantic_fallback_on_version_mismatch:
                m = "semantic"
                semantic_fallback_used = True
            else:
                raise ProfileVersionMismatchError(
                    "画像协同模型版本与当前活跃引擎不一致且缺少可重建账本，请重新构建画像后再比较（或仅在语义模式下比较）",
                    details={"profileA": va, "profileB": vb, "activeModelVersion": self.model_version},
                )

        # Per-space similarities
        sim_hybrid = float(np.dot(profile_a.fused_vec, profile_b.fused_vec)) if not incompatible_cf else 0.0
        sim_cf = float(np.dot(profile_a.cf_vec, profile_b.cf_vec)) if not incompatible_cf else 0.0
        sim_sem = float(np.dot(profile_a.sem_centered, profile_b.sem_centered))
        sim_sem_raw = float(np.dot(profile_a.sem_raw, profile_b.sem_raw))
        sim_ed = float(np.dot(profile_a.edlae_centered, profile_b.edlae_centered)) if not incompatible_cf else 0.0
        sim_mv = float(np.dot(profile_a.multvae_centered, profile_b.multvae_centered)) if not incompatible_cf else 0.0
        sim_als = float(np.dot(profile_a.als_centered, profile_b.als_centered)) if not incompatible_cf else 0.0
        sim_leg = float(np.dot(profile_a.legacy576_vec, profile_b.legacy576_vec)) if not incompatible_cf else 0.0
        sim_mc = self._multi_cluster_sim(profile_a, profile_b)

        recent_sim = None
        if float(np.linalg.norm(profile_a.sem_recent)) > 0.5 and float(np.linalg.norm(profile_b.sem_recent)) > 0.5:
            recent_sim = round(float(np.dot(profile_a.sem_recent, profile_b.sem_recent)), 4)

        raw_map = {
            "hybrid": sim_hybrid,
            "cf": sim_cf,
            "semantic": sim_sem,
            "edlae": sim_ed,
            "multvae": sim_mv,
            "als": sim_als,
            "legacy576": sim_leg,
        }
        min_n = min(profile_a.matched_count, profile_b.matched_count)
        primary_raw = raw_map[m]
        cal_score, match_prob, percentile, cal_cos, shrink_f = self.calibrate_score(
            primary_raw, mode=m, min_matched_count=min_n
        )
        tier_id, tier_label, tier_desc = _match_tier(cal_score)
        confidence, reliability, warnings = self._pair_confidence_and_reliability(
            profile_a, profile_b, va, vb, semantic_fallback_used=semantic_fallback_used
        )
        if reliability in ("low", "very_low"):
            tier_desc = f"{tier_desc}（注：至少一方样本较少，已施加经验贝叶斯保守收缩，结果仅供初步参考）"

        # Build detailed channel comparison (all modes calibrated with the same low-sample shrinkage!)
        channels = {}
        for cm in USER_SIM_MODES:
            if incompatible_cf and cm != "semantic":
                continue
            cs, cp, cpct, ccos, _ = self.calibrate_score(raw_map[cm], mode=cm, min_matched_count=min_n)
            channels[cm] = {
                "rawCosine": round(raw_map[cm], 4),
                "calibratedCosine": ccos,
                "calibratedScore": cs,
                "matchProbability": cp,
                "percentile": cpct,
            }
        channels["semanticRawCosine"] = round(sim_sem_raw, 4)
        if sim_mc is not None:
            channels["semanticMultiClusterCosine"] = round(sim_mc, 4)
        if recent_sim is not None:
            channels["recentSemanticCosine"] = recent_sim

        explanation = (
            self._explain_pair(profile_a, profile_b, raw_map, cal_score, tier_label, cover_lookup=cover_lookup)
            if include_explanation
            else {}
        )

        pair_mode = (
            "rich_vs_rich"
            if (profile_a.input_mode == "rich_history" and profile_b.input_mode == "rich_history")
            else ("sparse_vs_sparse" if (profile_a.input_mode == "sparse_ids" and profile_b.input_mode == "sparse_ids") else "rich_vs_sparse")
        )

        return {
            "modelVersion": self.model_version,
            "catalogVectorVersion": self.catalog_vector_version,
            "profileAlgoVersion": USER_SIM_ALGO_VERSION,
            "calibrationVersion": self.calibration_version,
            "mode": m,
            "pairInputMode": pair_mode,
            "score": cal_score,
            "rawCosine": round(primary_raw, 4),
            "calibratedCosine": cal_cos,
            "shrinkageFactor": shrink_f,
            "matchProbability": match_prob,
            "percentile": percentile,
            "confidence": confidence,
            "reliability": reliability,
            "warnings": warnings,
            "tier": {"id": tier_id, "label": tier_label, "description": tier_desc},
            "scoreSemantics": {
                "calibrationTarget": "balanced_same_taste_equivalence_posterior",
                "scoreMeaning": "在 50/50 平衡先验下，两份画像属于同一潜在品味等价类的校准后验概率（0–100%，非直接看番重合率）。",
                "confidenceMeaning": "由双方较少收藏量、协同暖覆盖率、输入完整度与版本一致性决定的估计稳定性（0–1），不等同于相似程度。",
                "shrinkageFormula": f"calibratedCosine = rawCosine * sqrt(min(nA, nB) / (min(nA, nB) + {LOW_SAMPLE_SHRINKAGE_TAU:g}))",
            },
            "channels": channels,
            "versionCompatibility": {
                "profileA": va["status"],
                "profileB": vb["status"],
                "autoRebuiltA": rebuilt_a,
                "autoRebuiltB": rebuilt_b,
                "semanticFallbackUsed": semantic_fallback_used,
            },
            "explanation": explanation,
            "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _explain_pair(
        self,
        pa: UserTasteProfile,
        pb: UserTasteProfile,
        raw_map: Dict[str, float],
        cal_score: float,
        tier_label: str,
        cover_lookup=None,
    ) -> dict:
        cat = self.catalog
        map_a = self._records_map(pa)
        map_b = self._records_map(pb)

        # Positive items per user (fallback to anchors if serialized profile stripped ledger)
        def _pos_set(rmap: Dict[int, Tuple[int, float, float]], anchors: List[dict]) -> Dict[int, Tuple[int, float, float]]:
            if rmap:
                out = {}
                for idx, (st, rt, _) in rmap.items():
                    if st != STATUS_DROPPED and not (1.0 <= rt <= 4.0):
                        w = 1.0 if rt == 0 else max(0.35, (rt - 4.0) / 4.0)
                        if st == STATUS_WISH:
                            w *= 0.45
                        elif st == STATUS_ON_HOLD:
                            w *= 0.35
                        out[idx] = (st, rt, w)
                return out
            out = {}
            for anc in anchors:
                idx = cat.id_to_idx.get(int(anc.get("subjectId", 0)), -1)
                if idx >= 0:
                    out[idx] = (int(anc.get("status", STATUS_COLLECT)), float(anc.get("rating", 0.0)), float(anc.get("salience", 1.0)))
            return out

        pos_a = _pos_set(map_a, pa.anchor_subjects)
        pos_b = _pos_set(map_b, pb.anchor_subjects)

        series_a = {cat.idx_to_series[i] for i in pos_a}
        series_b = {cat.idx_to_series[i] for i in pos_b}
        shared_series = series_a & series_b
        union_series = series_a | series_b
        series_jaccard = len(shared_series) / max(1, len(union_series))

        # 1. Shared favorites ranked by combined preference * IDF rarity (collapsing by series!)
        shared_favs_raw = []
        used_sk: Set[str] = set()
        for idx in set(pos_a.keys()) & set(pos_b.keys()):
            st_a, rt_a, wa = pos_a[idx]
            st_b, rt_b, wb = pos_b[idx]
            # Prioritize mutually enjoyed anime (not high/low clash)
            if rt_a > 0 and rt_b > 0 and abs(rt_a - rt_b) >= 3.0:
                continue
            idf = float(self.item_idf[idx])
            sal = math.sqrt(wa * wb) * (idf ** 0.85)
            shared_favs_raw.append((sal, idx, st_a, rt_a, st_b, rt_b, idf))
        shared_favs_raw.sort(key=lambda x: -x[0])

        shared_favorites: List[dict] = []
        for sal, idx, st_a, rt_a, st_b, rt_b, idf in shared_favs_raw:
            sk = cat.idx_to_series[idx]
            if sk in used_sk:
                continue
            used_sk.add(sk)
            sub = cat.subjects[idx]
            shared_favorites.append({
                "subjectId": sub.subject_id,
                "title": sub.display_title,
                "score": round(float(sub.score), 2),
                "ratingTotal": int(sub.rating_total),
                "statusA": STATUS_LABELS.get(st_a, ""),
                "ratingA": round(rt_a, 1),
                "statusB": STATUS_LABELS.get(st_b, ""),
                "ratingB": round(rt_b, 1),
                "isNiche": bool(idf >= self.niche_idf_threshold),
                "salience": round(float(sal), 3),
                "bgmUrl": f"https://bgm.tv/subject/{sub.subject_id}",
            })
            if len(shared_favorites) >= 8:
                break

        # 2. Rating agreement & rating clashes + shared drops
        shared_rated = [
            (idx, map_a[idx][1], map_b[idx][1])
            for idx in (set(map_a.keys()) & set(map_b.keys()))
            if map_a[idx][1] >= 1 and map_b[idx][1] >= 1
        ]
        rating_agreement = None
        if len(shared_rated) >= 2:
            ra = np.array([x[1] for x in shared_rated], dtype=np.float64)
            rb = np.array([x[2] for x in shared_rated], dtype=np.float64)
            mae = float(np.mean(np.abs(ra - rb)))
            pearson = float(np.corrcoef(ra, rb)[0, 1]) if (len(shared_rated) >= 4 and ra.std() > 1e-6 and rb.std() > 1e-6) else None
            rating_agreement = {
                "sharedRatedCount": len(shared_rated),
                "mae": round(mae, 3),
                "pearson": round(pearson, 4) if pearson is not None else None,
                "agreementScore": round(max(0.0, min(1.0, 1.0 - mae / 4.0)), 3),
            }

        clashes = []
        clash_sk: Set[str] = set()
        for idx in set(map_a.keys()) & set(map_b.keys()):
            st_a, rt_a, _ = map_a[idx]
            st_b, rt_b, _ = map_b[idx]
            a_neg = st_a == STATUS_DROPPED or (1 <= rt_a <= 5)
            b_neg = st_b == STATUS_DROPPED or (1 <= rt_b <= 5)
            a_high = rt_a >= 8 or (st_a == STATUS_COLLECT and rt_a == 0)
            b_high = rt_b >= 8 or (st_b == STATUS_COLLECT and rt_b == 0)
            gap = abs(rt_a - rt_b) if (rt_a > 0 and rt_b > 0) else (4.0 if ((a_neg and b_high) or (b_neg and a_high)) else 0.0)
            if gap >= 3.0 and ((a_neg and b_high) or (b_neg and a_high) or (rt_a >= 8 and 1 <= rt_b <= 5) or (rt_b >= 8 and 1 <= rt_a <= 5)):
                sk = cat.idx_to_series[idx]
                if sk in clash_sk:
                    continue
                clash_sk.add(sk)
                sub = cat.subjects[idx]
                clashes.append({
                    "subjectId": sub.subject_id,
                    "title": sub.display_title,
                    "statusA": STATUS_LABELS.get(st_a, ""),
                    "ratingA": round(rt_a, 1),
                    "statusB": STATUS_LABELS.get(st_b, ""),
                    "ratingB": round(rt_b, 1),
                    "gap": round(gap, 1),
                })
        clashes.sort(key=lambda x: -x["gap"])
        clashes = clashes[:4]

        drops_a = {i for i, (st, rt, _) in map_a.items() if st == STATUS_DROPPED or (1 <= rt <= 4)}
        drops_b = {i for i, (st, rt, _) in map_b.items() if st == STATUS_DROPPED or (1 <= rt <= 4)}
        shared_drops = [
            {"subjectId": cat.subjects[i].subject_id, "title": cat.subjects[i].display_title}
            for i in sorted(drops_a & drops_b)[:4]
        ]

        # 3. Cross-anime latent bridges (User A's anime X <-> User B's different anime Y!)
        cross_bridges: List[dict] = []
        top_a_idxs = [i for i, _ in sorted(pos_a.items(), key=lambda kv: -(kv[1][2] * self.item_idf[kv[0]]))[:36]]
        top_b_idxs = [i for i, _ in sorted(pos_b.items(), key=lambda kv: -(kv[1][2] * self.item_idf[kv[0]]))[:36]]
        if top_a_idxs and top_b_idxs:
            va_sem = cat.vectors[top_a_idxs]
            vb_sem = cat.vectors[top_b_idxs]
            va_cf = self.engine._als_norm[top_a_idxs]
            vb_cf = self.engine._als_norm[top_b_idxs]
            S_sem = va_sem @ vb_sem.T
            S_cf = va_cf @ vb_cf.T
            S_comb = 0.58 * S_cf + 0.42 * S_sem
            # Pick top distinct cross-series pairs
            flat_order = np.argsort(-S_comb.ravel())
            used_a: Set[str] = set()
            used_b: Set[str] = set()
            for flat_p in flat_order[:200]:
                ia = int(flat_p // len(top_b_idxs))
                ib = int(flat_p % len(top_b_idxs))
                ga, gb = top_a_idxs[ia], top_b_idxs[ib]
                ska, skb = cat.idx_to_series[ga], cat.idx_to_series[gb]
                if ska == skb or ska in series_b or skb in series_a:
                    continue
                if ska in used_a or skb in used_b:
                    continue
                if float(S_comb[ia, ib]) < 0.42:
                    break
                used_a.add(ska)
                used_b.add(skb)
                sa_sub, sb_sub = cat.subjects[ga], cat.subjects[gb]
                stags = sorted(cat.content_tag_sets[ga] & cat.content_tag_sets[gb])[:3]
                cross_bridges.append({
                    "subjectA": {"subjectId": sa_sub.subject_id, "title": sa_sub.display_title, "rating": round(pos_a[ga][1], 1)},
                    "subjectB": {"subjectId": sb_sub.subject_id, "title": sb_sub.display_title, "rating": round(pos_b[gb][1], 1)},
                    "combinedSim": round(float(S_comb[ia, ib]), 3),
                    "cfSim": round(float(S_cf[ia, ib]), 3),
                    "semanticSim": round(float(S_sem[ia, ib]), 3),
                    "sharedTags": stags,
                })
                if len(cross_bridges) >= 4:
                    break

        # 4. Shared tags & creators, plus signature unique anime per side
        shared_tags = [t for t in pa.top_tags if t in set(pb.top_tags)][:6]
        shared_creators = [c for c in pa.top_creators if c in set(pb.top_creators)][:4]

        def _unique_signatures(own_pos: Dict[int, Tuple[int, float, float]], other_series: Set[str], other_sem: np.ndarray) -> List[dict]:
            cands = []
            for idx, (_, rt, w) in own_pos.items():
                if cat.idx_to_series[idx] in other_series:
                    continue
                dist = 1.0 - float(np.dot(cat.vectors[idx], other_sem)) if float(np.linalg.norm(other_sem)) > 0.5 else 0.5
                score = w * float(self.item_idf[idx]) * (0.5 + dist)
                cands.append((score, idx, rt))
            cands.sort(key=lambda x: -x[0])
            res, seen_s = [], set()
            for _, idx, rt in cands:
                sk = cat.idx_to_series[idx]
                if sk in seen_s:
                    continue
                seen_s.add(sk)
                sub = cat.subjects[idx]
                res.append({"subjectId": sub.subject_id, "title": sub.display_title, "rating": round(rt, 1)})
                if len(res) >= 4:
                    break
            return res

        unique_a = _unique_signatures(pos_a, series_b, pb.sem_raw)
        unique_b = _unique_signatures(pos_b, series_a, pa.sem_raw)

        # Optionally attach covers to shared favorites
        if cover_lookup is not None and shared_favorites:
            covers = cover_lookup.lookup([x["subjectId"] for x in shared_favorites])
            for fav in shared_favorites:
                fav["coverUrl"] = covers.get(fav["subjectId"], "")

        # 5. Natural-language Chinese highlights & summary
        highlights: List[str] = []
        if shared_favorites:
            niche_shared = [f for f in shared_favorites if f["isNiche"]]
            names = "、".join(f"《{f['title']}》" for f in shared_favorites[:3])
            if niche_shared:
                highlights.append(f"双方在 {names} 等包含小众/高辨识度佳作的作品上产生直接共鸣（共同系列 {len(shared_series)} 个）")
            else:
                highlights.append(f"双方共同偏好 {names} 等 {len(shared_series)} 个系列作品")
        elif cross_bridges:
            b0 = cross_bridges[0]
            highlights.append(
                f"即使直接看番重合极低，用户 A 的《{b0['subjectA']['title']}》与用户 B 的《{b0['subjectB']['title']}》在协同人群与语义空间高度相近（{int(b0['combinedSim']*100)}%）"
            )

        if raw_map["cf"] > raw_map["semantic"] + 0.12:
            highlights.append("协同画像（ALS++/Mult-VAE++/EDLAE）契合度高于纯内容语义，说明两人属于典型的同圈层跨题材共鸣")
        elif raw_map["semantic"] > raw_map["cf"] + 0.12:
            highlights.append("EmbeddingGemma 内容语义契合度领先于协同共现，两人在题材氛围与叙事风格上高度一致")

        if shared_tags:
            highlights.append("共同核心偏好标签：" + " / ".join(shared_tags[:5]))
        if shared_creators:
            highlights.append("共同青睐的制作/主创：" + " / ".join(shared_creators[:3]))
        if rating_agreement is not None:
            r_str = f"，相关系数 r={rating_agreement['pearson']:.2f}" if rating_agreement["pearson"] is not None else ""
            highlights.append(f"共同评分 {rating_agreement['sharedRatedCount']} 部作品，平均分差 MAE={rating_agreement['mae']:.2f}{r_str}")
        if clashes:
            c0 = clashes[0]
            highlights.append(f"显著评价分歧：《{c0['title']}》（A: {c0['ratingA'] or c0['statusA']} vs B: {c0['ratingB'] or c0['statusB']}）")

        summary = f"综合契合度 {cal_score:.1f}%（{tier_label}）"
        if highlights:
            summary = f"{summary} — {highlights[0]}"

        return {
            "summary": summary,
            "highlights": highlights,
            "directOverlap": {
                "sharedSeriesCount": len(shared_series),
                "seriesJaccard": round(series_jaccard, 4),
            },
            "sharedFavorites": shared_favorites,
            "crossAnimeBridges": cross_bridges,
            "sharedTags": shared_tags,
            "sharedCreators": shared_creators,
            "ratingAgreement": rating_agreement,
            "sharedDrops": shared_drops,
            "divergences": {
                "ratingClashes": clashes,
                "uniqueToA": unique_a,
                "uniqueToB": unique_b,
            },
        }


class UserProfileIndex:
    """Thread-safe pure-NumPy in-memory index for fast exact top-K similar-user retrieval."""

    def __init__(self, sim_engine: UserSimilarityEngine):
        self.sim_engine = sim_engine
        self._profiles: Dict[str, UserTasteProfile] = {}
        self._labels: Dict[str, str] = {}
        self._ids: List[str] = []
        self._mats: Dict[str, np.ndarray] = {}
        self._dirty: bool = True

    def upsert(self, user_id: str, profile: UserTasteProfile, display_name: str = "") -> None:
        self._profiles[str(user_id)] = profile
        self._labels[str(user_id)] = display_name or str(user_id)
        self._dirty = True

    def remove(self, user_id: str) -> bool:
        existed = str(user_id) in self._profiles
        self._profiles.pop(str(user_id), None)
        self._labels.pop(str(user_id), None)
        if existed:
            self._dirty = True
        return existed

    def size(self) -> int:
        return len(self._profiles)

    def _rebuild_if_needed(self) -> None:
        if not self._dirty:
            return
        self._ids = list(self._profiles.keys())
        self._mats = {}
        if self._ids:
            for m in USER_SIM_MODES:
                self._mats[m] = np.stack([self._profiles[uid].vector_for_mode(m) for uid in self._ids], axis=0).astype(np.float32)
        self._dirty = False

    def memory_footprint_mb(self) -> float:
        self._rebuild_if_needed()
        total = sum(a.nbytes for a in self._mats.values())
        return round(total / (1024 * 1024), 3)

    def query(
        self,
        query_profile: UserTasteProfile,
        top_k: int = 10,
        mode: str = "hybrid",
        exclude_ids: Optional[Set[str]] = None,
        include_explanations: bool = True,
        cover_lookup=None,
    ) -> Tuple[List[dict], dict]:
        t0 = time.perf_counter()
        m = (mode or "hybrid").lower().strip()
        if m not in USER_SIM_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {USER_SIM_MODES}")
        self._rebuild_if_needed()
        if not self._ids:
            return [], {"mode": m, "poolSize": 0, "latencyMs": 0.0}

        q_vec = query_profile.vector_for_mode(m)
        mat = self._mats[m]
        sims = (mat @ q_vec).astype(np.float32)

        excl = exclude_ids or set()
        if excl:
            for pos, uid in enumerate(self._ids):
                if uid in excl:
                    sims[pos] = -2.0

        k_eff = min(max(1, top_k), len(self._ids))
        top_pos = np.argpartition(sims, -k_eff)[-k_eff:]
        top_pos = top_pos[np.argsort(-sims[top_pos], kind="mergesort")]

        results: List[dict] = []
        for pos in top_pos:
            pos_i = int(pos)
            if sims[pos_i] <= -1.5:
                continue
            uid = self._ids[pos_i]
            cand_prof = self._profiles[uid]
            cmp_res = self.sim_engine.compare_profiles(
                query_profile,
                cand_prof,
                mode=m,
                include_explanation=include_explanations,
                cover_lookup=cover_lookup,
            )
            results.append({
                "candidateId": uid,
                "displayName": self._labels.get(uid, uid),
                "score": cmp_res["score"],
                "rawCosine": cmp_res["rawCosine"],
                "calibratedCosine": cmp_res["calibratedCosine"],
                "shrinkageFactor": cmp_res["shrinkageFactor"],
                "percentile": cmp_res["percentile"],
                "confidence": cmp_res["confidence"],
                "reliability": cmp_res["reliability"],
                "warnings": cmp_res["warnings"],
                "tier": cmp_res["tier"],
                "channels": cmp_res["channels"],
                "profileSummary": cand_prof.summary_dict(),
                "explanation": cmp_res["explanation"] if include_explanations else None,
            })

        return results, {
            "mode": m,
            "poolSize": len(self._ids),
            "returned": len(results),
            "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
        }


class _NamespaceVectorCache:
    """Contiguous geometric-growth float32 matrix cache supporting O(1) incremental upsert & swap-remove."""

    def __init__(self) -> None:
        self.ids: List[str] = []
        self.id_to_pos: Dict[str, int] = {}
        self.labels: List[str] = []
        self.profiles: List[UserTasteProfile] = []
        self.matched_counts: np.ndarray = np.empty(0, dtype=np.int32)
        self._mats: Dict[str, np.ndarray] = {}
        self._capacity: int = 0
        self._count: int = 0

    def _ensure_capacity(self, needed: int, sample_profile: UserTasteProfile) -> None:
        if needed <= self._capacity:
            return
        new_cap = max(needed, max(16, int(self._capacity * 1.5) + 16))
        new_mc = np.zeros(new_cap, dtype=np.int32)
        if self._count > 0:
            new_mc[: self._count] = self.matched_counts[: self._count]
        self.matched_counts = new_mc
        for m in USER_SIM_MODES:
            dim = len(sample_profile.vector_for_mode(m))
            new_mat = np.zeros((new_cap, dim), dtype=np.float32)
            if self._count > 0 and m in self._mats and self._mats[m].shape[1] == dim:
                new_mat[: self._count] = self._mats[m][: self._count]
            self._mats[m] = new_mat
        self._capacity = new_cap

    def upsert(self, user_id: str, profile: UserTasteProfile, display_name: str = "") -> None:
        uid = str(user_id)
        lbl = display_name or uid
        pos = self.id_to_pos.get(uid)
        if pos is not None:
            # Handle rare vector-dimension shift on model architecture upgrade cleanly
            if any(m not in self._mats or self._mats[m].shape[1] != len(profile.vector_for_mode(m)) for m in USER_SIM_MODES):
                self._rebuild_from_profiles(uid, profile, lbl)
                return
            self.profiles[pos] = profile
            self.labels[pos] = lbl
            self.matched_counts[pos] = int(profile.matched_count)
            for m in USER_SIM_MODES:
                self._mats[m][pos] = profile.vector_for_mode(m)
            return

        if self._count > 0 and any(m not in self._mats or self._mats[m].shape[1] != len(profile.vector_for_mode(m)) for m in USER_SIM_MODES):
            self._rebuild_from_profiles(uid, profile, lbl)
            return

        self._ensure_capacity(self._count + 1, profile)
        pos = self._count
        self.ids.append(uid)
        self.id_to_pos[uid] = pos
        self.labels.append(lbl)
        self.profiles.append(profile)
        self.matched_counts[pos] = int(profile.matched_count)
        for m in USER_SIM_MODES:
            self._mats[m][pos] = profile.vector_for_mode(m)
        self._count += 1

    def _rebuild_from_profiles(self, uid: str, profile: UserTasteProfile, lbl: str) -> None:
        existing = {u: (self.profiles[i], self.labels[i]) for i, u in enumerate(self.ids)}
        existing[uid] = (profile, lbl)
        self.ids.clear()
        self.id_to_pos.clear()
        self.labels.clear()
        self.profiles.clear()
        self._mats.clear()
        self._capacity = 0
        self._count = 0
        for u, (p, l) in existing.items():
            # Only re-insert dimension-compatible rows
            if all(len(p.vector_for_mode(m)) == len(profile.vector_for_mode(m)) for m in USER_SIM_MODES):
                self.upsert(u, p, l)

    def remove(self, user_id: str) -> bool:
        uid = str(user_id)
        pos = self.id_to_pos.pop(uid, None)
        if pos is None:
            return False
        last = self._count - 1
        if pos != last:
            moved_id = self.ids[last]
            self.ids[pos] = moved_id
            self.id_to_pos[moved_id] = pos
            self.labels[pos] = self.labels[last]
            self.profiles[pos] = self.profiles[last]
            self.matched_counts[pos] = self.matched_counts[last]
            for m in USER_SIM_MODES:
                self._mats[m][pos] = self._mats[m][last]
        self.ids.pop()
        self.labels.pop()
        self.profiles.pop()
        self._count -= 1
        return True

    def memory_bytes(self) -> int:
        return sum(a.nbytes for a in self._mats.values()) + self.matched_counts.nbytes


class ManagedUserIndex:
    """Persistent (SQLite WAL) + O(1) incremental in-memory full-pool user profile index.

    Designed for Fanji's account service and large-scale similar-user retrieval:
      - No 64-candidate limit; no per-request index rebuild.
      - Namespace-isolated (`default`, `fanji`, `presets`, etc.) with zlib-compressed profile storage.
      - O(1) incremental upsert & swap-remove in contiguous float32 RAM matrices.
      - Strict model-version compatibility masking during query + `rebuild_stale()` after hot-reload.
    """

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path is not None else None
        self._lock = threading.RLock()
        self._caches: Dict[str, _NamespaceVectorCache] = {}
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as db, db:
                db.executescript("""
                    PRAGMA journal_mode=WAL;
                    CREATE TABLE IF NOT EXISTS user_profiles_v1 (
                        namespace TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        display_name TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        catalog_vector_version INTEGER NOT NULL,
                        profile_algo_version TEXT NOT NULL,
                        calibration_version TEXT NOT NULL,
                        input_mode TEXT NOT NULL,
                        matched_count INTEGER NOT NULL,
                        warm_coverage REAL NOT NULL,
                        activity_tier TEXT NOT NULL,
                        updated_at_utc TEXT NOT NULL,
                        profile_blob BLOB NOT NULL,
                        PRIMARY KEY (namespace, user_id)
                    );
                    CREATE INDEX IF NOT EXISTS user_profiles_v1_ver
                        ON user_profiles_v1(namespace, model_version, profile_algo_version);
                """)
            self._load_all_from_db()

    def _connect(self) -> sqlite3.Connection:
        assert self.db_path is not None
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    def _load_all_from_db(self) -> None:
        if self.db_path is None:
            return
        with self._lock, closing(self._connect()) as db:
            rows = db.execute(
                "SELECT namespace, user_id, display_name, profile_blob FROM user_profiles_v1 ORDER BY namespace, user_id"
            ).fetchall()
        with self._lock:
            self._caches.clear()
            for ns, uid, label, blob in rows:
                try:
                    raw = json.loads(zlib.decompress(blob).decode("utf-8"))
                    prof = UserTasteProfile.from_dict(raw)
                    cache = self._caches.setdefault(str(ns), _NamespaceVectorCache())
                    cache.upsert(str(uid), prof, display_name=str(label))
                except Exception:
                    continue

    def _serialize_blob(self, profile: UserTasteProfile) -> bytes:
        raw = json.dumps(
            profile.to_dict(include_vectors=True, include_incremental_state=True, compact_fp16=True),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return zlib.compress(raw, level=5)

    def _db_row_tuple(self, namespace: str, user_id: str, display_name: str, profile: UserTasteProfile) -> tuple:
        return (
            namespace,
            user_id,
            display_name or user_id,
            profile.model_version,
            int(profile.catalog_vector_version),
            profile.profile_algo_version,
            profile.calibration_version,
            profile.input_mode,
            int(profile.matched_count),
            float(profile.warm_coverage),
            profile.activity_tier,
            profile.updated_at_utc,
            self._serialize_blob(profile),
        )

    def get(self, namespace: str, user_id: str) -> Optional[Tuple[UserTasteProfile, str]]:
        ns = str(namespace or "default")
        uid = str(user_id)
        with self._lock:
            cache = self._caches.get(ns)
            if cache is None:
                return None
            pos = cache.id_to_pos.get(uid)
            if pos is None:
                return None
            return cache.profiles[pos], cache.labels[pos]

    def upsert(
        self,
        namespace: str,
        user_id: str,
        profile: UserTasteProfile,
        display_name: str = "",
        persist: bool = True,
    ) -> None:
        ns = str(namespace or "default")
        uid = str(user_id)
        lbl = display_name or uid
        row_t = self._db_row_tuple(ns, uid, lbl, profile) if (persist and self.db_path is not None) else None
        with self._lock:
            if row_t is not None:
                with closing(self._connect()) as db, db:
                    db.execute(
                        "INSERT OR REPLACE INTO user_profiles_v1 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        row_t,
                    )
            cache = self._caches.setdefault(ns, _NamespaceVectorCache())
            cache.upsert(uid, profile, display_name=lbl)

    def batch_upsert(
        self,
        namespace: str,
        entries: Sequence[Tuple[str, UserTasteProfile, str]],
        persist: bool = True,
    ) -> int:
        ns = str(namespace or "default")
        if not entries:
            return 0
        rows = (
            [self._db_row_tuple(ns, str(uid), lbl or str(uid), prof) for uid, prof, lbl in entries]
            if (persist and self.db_path is not None)
            else None
        )
        with self._lock:
            if rows is not None:
                with closing(self._connect()) as db, db:
                    db.executemany(
                        "INSERT OR REPLACE INTO user_profiles_v1 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        rows,
                    )
            cache = self._caches.setdefault(ns, _NamespaceVectorCache())
            for uid, prof, lbl in entries:
                cache.upsert(str(uid), prof, display_name=lbl or str(uid))
        return len(entries)

    def delete(self, namespace: str, user_ids: Sequence[str], persist: bool = True) -> int:
        ns = str(namespace or "default")
        uids = [str(u) for u in user_ids if str(u)]
        if not uids:
            return 0
        removed = 0
        with self._lock:
            if persist and self.db_path is not None:
                placeholders = ",".join("?" for _ in uids)
                with closing(self._connect()) as db, db:
                    db.execute(
                        f"DELETE FROM user_profiles_v1 WHERE namespace = ? AND user_id IN ({placeholders})",
                        (ns, *uids),
                    )
            cache = self._caches.get(ns)
            if cache is not None:
                for uid in uids:
                    if cache.remove(uid):
                        removed += 1
                if cache._count == 0:
                    self._caches.pop(ns, None)
        return removed

    def replace_ephemeral_namespace(
        self,
        namespace: str,
        entries: Sequence[Tuple[str, UserTasteProfile, str]],
    ) -> int:
        """Atomically replace an in-memory-only namespace (e.g., pre-warmed `presets`)."""
        ns = str(namespace)
        new_cache = _NamespaceVectorCache()
        for uid, prof, lbl in entries:
            new_cache.upsert(str(uid), prof, display_name=lbl or str(uid))
        with self._lock:
            self._caches[ns] = new_cache
        return new_cache._count

    def rebuild_stale(
        self,
        sim_engine: UserSimilarityEngine,
        namespace: Optional[str] = None,
        include_catalog_drift: bool = False,
        persist: bool = True,
    ) -> dict:
        """Re-encode indexed profiles whose model/algo (or optionally catalog) version is stale."""
        t0 = time.perf_counter()
        rebuilt = 0
        skipped_no_ledger = 0
        already_fresh = 0
        with self._lock:
            target_ns = [str(namespace)] if namespace is not None else list(self._caches.keys())
            for ns in target_ns:
                cache = self._caches.get(ns)
                if cache is None or cache._count == 0:
                    continue
                updates: List[Tuple[str, UserTasteProfile, str]] = []
                for pos in range(cache._count):
                    uid = cache.ids[pos]
                    prof = cache.profiles[pos]
                    lbl = cache.labels[pos]
                    vc = sim_engine.check_profile_version(prof)
                    needs = (not vc["compatibleForDirectCompare"]) or (
                        include_catalog_drift and vc["status"] != "exact_match"
                    )
                    if not needs:
                        already_fresh += 1
                        continue
                    if not vc["canAutoRebuildFromLedger"]:
                        skipped_no_ledger += 1
                        continue
                    new_prof, _ = sim_engine.update_profile(prof)
                    updates.append((uid, new_prof, lbl))
                if updates:
                    self.batch_upsert(ns, updates, persist=(persist and ns != "presets"))
                    rebuilt += len(updates)
        return {
            "rebuiltCount": rebuilt,
            "alreadyFreshCount": already_fresh,
            "skippedNoLedgerCount": skipped_no_ledger,
            "activeModelVersion": sim_engine.model_version,
            "activeCatalogVersion": sim_engine.catalog_vector_version,
            "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def status(self, sim_engine: Optional[UserSimilarityEngine] = None) -> dict:
        with self._lock:
            ns_stats = {}
            total = 0
            exact_cnt = 0
            stale_model_cnt = 0
            stale_cat_cnt = 0
            ram_bytes = 0
            for ns, cache in sorted(self._caches.items()):
                n_ns = cache._count
                total += n_ns
                ram_bytes += cache.memory_bytes()
                ns_exact = ns_stale_m = ns_stale_c = 0
                if sim_engine is not None:
                    for pos in range(n_ns):
                        vc = sim_engine.check_profile_version(cache.profiles[pos])
                        if vc["status"] == "exact_match":
                            ns_exact += 1
                        elif vc["status"] == "catalog_drifted_compatible":
                            ns_stale_c += 1
                        else:
                            ns_stale_m += 1
                exact_cnt += ns_exact
                stale_model_cnt += ns_stale_m
                stale_cat_cnt += ns_stale_c
                ns_stats[ns] = {
                    "count": n_ns,
                    "ramMb": round(cache.memory_bytes() / (1024 * 1024), 3),
                    "exactVersionCount": ns_exact,
                    "staleCatalogCount": ns_stale_c,
                    "staleModelCount": ns_stale_m,
                }
        db_mb = round(self.db_path.stat().st_size / (1024 * 1024), 3) if (self.db_path and self.db_path.exists()) else 0.0
        return {
            "persistent": self.db_path is not None,
            "totalIndexed": total,
            "exactVersionCount": exact_cnt,
            "staleCatalogCount": stale_cat_cnt,
            "staleModelCount": stale_model_cnt,
            "ramFootprintMb": round(ram_bytes / (1024 * 1024), 3),
            "diskDbMb": db_mb,
            "namespaces": ns_stats,
        }

    def query(
        self,
        query_profile: UserTasteProfile,
        sim_engine: UserSimilarityEngine,
        namespaces: Sequence[str] = ("default",),
        top_k: int = 10,
        mode: str = "hybrid",
        exclude_ids: Optional[Set[str]] = None,
        min_matched_count: int = 0,
        include_explanations: bool = True,
        adhoc_candidates: Optional[Sequence[Tuple[str, UserTasteProfile, str]]] = None,
        cover_lookup=None,
    ) -> Tuple[List[dict], dict]:
        """Fast exact pure-NumPy top-K retrieval across persistent namespaces + optional ad-hoc candidates (zero rebuild)."""
        t0 = time.perf_counter()
        m = (mode or "hybrid").lower().strip()
        if m not in USER_SIM_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {USER_SIM_MODES}")

        # Ensure query profile matches active model version if collaborative mode is requested
        qv = sim_engine.check_profile_version(query_profile)
        if not qv["compatibleForDirectCompare"] and m != "semantic":
            if qv["canAutoRebuildFromLedger"]:
                query_profile, _ = sim_engine.update_profile(query_profile)
            else:
                raise ProfileVersionMismatchError(
                    "查询画像模型版本与当前活跃引擎不一致，请先重建画像",
                    details={"queryProfile": qv, "activeModelVersion": sim_engine.model_version},
                )

        q_vec = query_profile.vector_for_mode(m)
        excl = exclude_ids or set()
        scored_pool: List[Tuple[float, str, UserTasteProfile, str]] = []
        pool_total = 0
        skipped_incompat = 0
        seen_ids: Set[str] = set()

        with self._lock:
            for ns in namespaces:
                cache = self._caches.get(str(ns))
                if cache is None or cache._count == 0 or m not in cache._mats:
                    continue
                n_ns = cache._count
                mat = cache._mats[m][:n_ns]
                if mat.shape[1] != len(q_vec):
                    skipped_incompat += n_ns
                    continue
                sims = (mat @ q_vec).astype(np.float32)

                # Mask incompatible collaborative versions & min_matched_count & exclusions before argpartition
                valid_mask = np.ones(n_ns, dtype=bool)
                if min_matched_count > 0:
                    valid_mask &= cache.matched_counts[:n_ns] >= min_matched_count
                if m != "semantic":
                    act_mv = sim_engine.model_version
                    act_av = USER_SIM_ALGO_VERSION
                    for pos in range(n_ns):
                        p_i = cache.profiles[pos]
                        if p_i.model_version != act_mv or p_i.profile_algo_version != act_av:
                            valid_mask[pos] = False
                            skipped_incompat += 1
                if excl:
                    for ex_id in excl:
                        epos = cache.id_to_pos.get(ex_id)
                        if epos is not None:
                            valid_mask[epos] = False

                pool_total += int(valid_mask.sum())
                sims_masked = np.where(valid_mask, sims, -2.0)
                k_take = min(max(top_k * 2, top_k + 8), n_ns)
                top_pos = np.argpartition(sims_masked, -k_take)[-k_take:]
                top_pos = top_pos[np.argsort(-sims_masked[top_pos], kind="mergesort")]
                for pos in top_pos:
                    pi = int(pos)
                    if sims_masked[pi] <= -1.5:
                        break
                    uid = cache.ids[pi]
                    if uid in seen_ids:
                        continue
                    seen_ids.add(uid)
                    scored_pool.append((float(sims_masked[pi]), uid, cache.profiles[pi], cache.labels[pi]))

        # Merge optional ad-hoc candidates (outside the index lock!)
        if adhoc_candidates:
            for uid, prof, lbl in adhoc_candidates:
                if uid in excl or uid in seen_ids:
                    continue
                if min_matched_count > 0 and prof.matched_count < min_matched_count:
                    continue
                vc = sim_engine.check_profile_version(prof)
                if not vc["compatibleForDirectCompare"] and m != "semantic":
                    if vc["canAutoRebuildFromLedger"]:
                        prof, _ = sim_engine.update_profile(prof)
                    else:
                        skipped_incompat += 1
                        continue
                pool_total += 1
                seen_ids.add(uid)
                sim_val = float(np.dot(prof.vector_for_mode(m), q_vec))
                scored_pool.append((sim_val, uid, prof, lbl or uid))

        scored_pool.sort(key=lambda x: (-x[0], x[1]))
        results: List[dict] = []
        for _, uid, cand_prof, lbl in scored_pool[:top_k]:
            cmp_res = sim_engine.compare_profiles(
                query_profile,
                cand_prof,
                mode=m,
                include_explanation=include_explanations,
                cover_lookup=cover_lookup,
            )
            results.append({
                "candidateId": uid,
                "displayName": lbl,
                "score": cmp_res["score"],
                "rawCosine": cmp_res["rawCosine"],
                "calibratedCosine": cmp_res["calibratedCosine"],
                "shrinkageFactor": cmp_res["shrinkageFactor"],
                "percentile": cmp_res["percentile"],
                "confidence": cmp_res["confidence"],
                "reliability": cmp_res["reliability"],
                "warnings": cmp_res["warnings"],
                "tier": cmp_res["tier"],
                "channels": cmp_res["channels"],
                "profileSummary": cand_prof.summary_dict(),
                "explanation": cmp_res["explanation"] if include_explanations else None,
            })

        return results, {
            "mode": m,
            "namespaces": list(namespaces),
            "poolSize": pool_total,
            "returned": len(results),
            "skippedIncompatibleCount": skipped_incompat,
            "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
        }
