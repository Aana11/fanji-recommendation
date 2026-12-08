"""Reusable Data Processing, Snapshot Versioning, and Model Packaging Pipeline for Recommendation Core 3.0.

Decouples data acquisition from training so the EXACT SAME deterministic pipeline handles:
  - Historical research baseline (bangumi15M 2023)
  - Future self-maintained Bangumi v0 API incremental shards (2023-2026+)
  - Future opt-in anonymized Fanji first-party interaction shards

Enforces:
  1. Strict one-way salted anonymization (no raw username/account ID ever persisted)
  2. Catalog alignment & NSFW exclusion pinned to Fanji's EmbeddingGemma snapshot vectorVersion
  3. Deduplication by latest updated_at per (anon_user_hash, subject_id)
  4. Optional time-decay weighting & configurable rolling time window
  5. Immutable versioned DatasetManifest & ModelPackManifest with SHA-256 checksums & quality gates
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .catalog import Catalog
from .config import STATUS_COLLECT, STATUS_DOING, STATUS_DROPPED, STATUS_ON_HOLD, STATUS_WISH

SCHEMA_VERSION = 1


@dataclass
class DatasetManifest:
    schema_version: int
    dataset_version: str
    created_at_utc: str
    catalog_vector_version: int
    catalog_base_sha256: str
    source_batches: List[str]
    time_window_min_utc: str
    time_window_max_utc: str
    time_decay_half_life_years: Optional[float]
    raw_rows: int
    dedup_rows: int
    mapped_non_nsfw_rows: int
    n_users: int
    n_active_items_ge5: int
    n_active_items_ge15: int
    recent_2y_item_coverage: float
    artifacts: Dict[str, dict]  # filename -> {bytes, sha256}


@dataclass
class ModelPackManifest:
    schema_version: int
    model_version: str
    created_at_utc: str
    dataset_version: str
    catalog_vector_version: int
    model_family: str
    hyperparams: dict
    quantization: str  # fp32 / fp16 / int8
    quality_gate_passed: bool
    validation_metrics: dict
    artifacts: Dict[str, dict]


def file_sha256(path: Path) -> Tuple[int, str]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            h.update(chunk)
    return size, h.hexdigest()


def anonymize_user_id(raw_uid: str, salt: str) -> str:
    """One-way salted SHA-256 prefix (16 hex chars = 64 bits); raw UID is discarded immediately."""
    return hashlib.sha256(f"{salt}:{raw_uid}".encode("utf-8")).hexdigest()[:16]


def compute_preference_weights(
    status: np.ndarray,
    rating: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    half_life_years: Optional[float] = None,
    superlike_boost: float = 1.0,
) -> np.ndarray:
    """Unified preference weight combining Bangumi status, explicit 1-10 rating, and optional time decay."""
    w = np.zeros(len(status), dtype=np.float32)
    w[status == STATUS_WISH] = 0.35
    w[(status == STATUS_ON_HOLD) & (rating >= 7)] = 0.25
    w[(status == STATUS_DOING) & (rating == 0)] = 0.75
    m_dr = (status == STATUS_DOING) & (rating >= 5)
    w[m_dr] = 0.75 * (0.4 + 0.1 * rating[m_dr])
    w[(status == STATUS_COLLECT) & (rating == 0)] = 0.85
    w[(status == STATUS_COLLECT) & (rating >= 5) & (rating <= 6)] = 0.35
    w[(status == STATUS_COLLECT) & (rating == 7)] = 0.80
    w[(status == STATUS_COLLECT) & (rating == 8)] = 1.00
    w[(status == STATUS_COLLECT) & (rating == 9)] = 1.25 * superlike_boost
    w[(status == STATUS_COLLECT) & (rating == 10)] = 1.50 * superlike_boost

    if timestamps is not None and half_life_years is not None and half_life_years > 0 and len(timestamps) > 0:
        max_ts = float(timestamps.max())
        age_y = np.maximum(0.0, (max_ts - timestamps.astype(np.float64)) / (365.25 * 86400.0))
        w = (w * np.power(0.5, age_y / half_life_years)).astype(np.float32)
    return w


def build_versioned_dataset_snapshot(
    shard_paths: List[Path],
    catalog: Catalog,
    out_dir: Path,
    dataset_version: str,
    min_user_interactions: int = 3,
    min_timestamp_sec: Optional[int] = None,
    time_decay_half_life_years: Optional[float] = 3.0,
) -> DatasetManifest:
    """Merge standardized Parquet/CSV interaction shards into an immutable, checksummed DatasetManifest.

    Expected columns in each shard:
      anon_user_hash (str), subject_id (int), status (int 1..5), rating (int 0..10), updated_at (int unix sec)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    source_batches = []
    for p in shard_paths:
        source_batches.append(p.name)
        if p.suffix == ".parquet":
            frames.append(pd.read_parquet(p))
        else:
            frames.append(pd.read_csv(p))
    if not frames:
        raise ValueError("No input interaction shards provided")

    df = pd.concat(frames, ignore_index=True)
    raw_rows = len(df)

    # Deduplicate keeping latest updated_at per (anon_user_hash, subject_id)
    df = df.sort_values("updated_at", kind="mergesort")
    df = df.drop_duplicates(subset=["anon_user_hash", "subject_id"], keep="last")
    dedup_rows = len(df)

    if min_timestamp_sec is not None:
        df = df[df["updated_at"] >= min_timestamp_sec]

    # Map subject_id to Fanji catalog idx & exclude NSFW
    max_sid = max(int(df["subject_id"].max()), int(catalog.idx_to_id.max()))
    sid_to_idx = np.full(max_sid + 1, -1, dtype=np.int32)
    for idx, sid in enumerate(catalog.idx_to_id):
        sid_to_idx[int(sid)] = idx
    sids = df["subject_id"].values.astype(np.int64)
    mapped = np.where((sids >= 0) & (sids <= max_sid), sid_to_idx[np.clip(sids, 0, max_sid)], -1)
    valid = (mapped >= 0)
    valid[valid] &= catalog.non_nsfw_mask[mapped[valid]]

    df = df.loc[valid].copy()
    df["item_idx"] = mapped[valid]
    mapped_non_nsfw_rows = len(df)

    weights = compute_preference_weights(
        df["status"].values.astype(np.int8),
        df["rating"].values.astype(np.int8),
        df["updated_at"].values.astype(np.int64),
        half_life_years=time_decay_half_life_years,
    )
    pos = weights > 0
    df = df.loc[pos].copy()
    df["weight"] = weights[pos]

    u_codes, _ = pd.factorize(df["anon_user_hash"], sort=False)
    u_cnt = np.bincount(u_codes)
    keep_u = u_cnt >= min_user_interactions
    keep_mask = keep_u[u_codes]
    df = df.loc[keep_mask].copy()
    u_final, _ = pd.factorize(df["anon_user_hash"], sort=False)
    n_users = int(u_final.max()) + 1 if len(u_final) > 0 else 0

    mat = sp.csr_matrix(
        (df["weight"].values.astype(np.float32), (u_final.astype(np.int32), df["item_idx"].values.astype(np.int32))),
        shape=(n_users, catalog.n_items),
        dtype=np.float32,
    )
    mat_path = out_dir / "train_ui.npz"
    sp.save_npz(mat_path, mat)

    item_nnz = np.diff(mat.tocsc().indptr)
    # Coverage of anime released within the last 2 years relative to max interaction timestamp
    max_ts = int(df["updated_at"].max()) if len(df) > 0 else 0
    min_ts = int(df["updated_at"].min()) if len(df) > 0 else 0
    max_year = time.gmtime(max_ts).tm_year if max_ts > 0 else 2026
    recent_cutoff_date = f"{max_year - 2:04d}-01-01"
    recent_items = [s.idx for s in catalog.subjects if not s.nsfw and s.date >= recent_cutoff_date and s.rating_total >= 100]
    recent_cov = sum(1 for i in recent_items if item_nnz[i] >= 5) / max(1, len(recent_items))

    sz, sha = file_sha256(mat_path)
    manifest = DatasetManifest(
        schema_version=SCHEMA_VERSION,
        dataset_version=dataset_version,
        created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        catalog_vector_version=int(catalog.manifest["vectorVersion"]),
        catalog_base_sha256=str(catalog.manifest["base"]["sha256"]),
        source_batches=source_batches,
        time_window_min_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(min_ts)) if min_ts else "",
        time_window_max_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(max_ts)) if max_ts else "",
        time_decay_half_life_years=time_decay_half_life_years,
        raw_rows=raw_rows,
        dedup_rows=dedup_rows,
        mapped_non_nsfw_rows=mapped_non_nsfw_rows,
        n_users=n_users,
        n_active_items_ge5=int((item_nnz >= 5).sum()),
        n_active_items_ge15=int((item_nnz >= 15).sum()),
        recent_2y_item_coverage=round(recent_cov, 4),
        artifacts={"train_ui.npz": {"bytes": sz, "sha256": sha}},
    )
    (out_dir / "dataset_manifest.json").write_text(json.dumps(asdict(manifest), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
