"""Reusable Data Processing, Reconciliation, and Versioned Manifest Pipeline for Core 3.0.

Handles both Parquet shards (local workstation / pandas) and gzipped JSONL shards
(lightweight zero-dependency server collector), enforcing:
  1. One-way salted SHA-256 anonymization (16 hex chars)
  2. Window-safe periodic reconciliation tombstones
  3. Catalog alignment & strict NSFW exclusion
  4. Deduplication by latest updated_at per (anon_user_hash, subject_id)
  5. SHA-256 immutable DatasetManifest & ModelPackManifest
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from .catalog import Catalog
from .constants import (
    SCHEMA_VERSION,
    STATUS_COLLECT,
    STATUS_DOING,
    STATUS_DROPPED,
    STATUS_ON_HOLD,
    STATUS_WISH,
)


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
    artifacts: Dict[str, dict]


@dataclass
class ModelPackManifest:
    schema_version: int
    model_version: str
    created_at_utc: str
    dataset_version: str
    catalog_vector_version: int
    model_family: str
    hyperparams: dict
    quantization: str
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


def read_shard_dataframe(path: Path):
    """Read a single anonymous interaction shard (.parquet, .jsonl.gz, .jsonl, or .csv) into a DataFrame."""
    import pandas as pd

    name = path.name.lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    if name.endswith(".jsonl.gz") or name.endswith(".jsonl"):
        opener = gzip.open if name.endswith(".gz") else open
        rows = []
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                r = json.loads(s)
                if isinstance(r, list) and len(r) == 5:
                    rows.append((str(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4])))
                elif isinstance(r, dict):
                    rows.append((
                        str(r["anon_user_hash"]),
                        int(r["subject_id"]),
                        int(r["status"]),
                        int(r["rating"]),
                        int(r["updated_at"]),
                    ))
        df = pd.DataFrame(rows, columns=["anon_user_hash", "subject_id", "status", "rating", "updated_at"])
        if len(df) > 0:
            df["subject_id"] = df["subject_id"].astype(np.int32)
            df["status"] = df["status"].astype(np.int8)
            df["rating"] = df["rating"].astype(np.int8)
            df["updated_at"] = df["updated_at"].astype(np.int64)
        return df
    return pd.read_csv(path)


def discover_shard_files(shards_dir: Path) -> Tuple[List[Path], List[Path]]:
    """Return sorted (base_shards, reconcile_shards) supporting both .parquet and .jsonl.gz."""
    base: List[Path] = []
    rec: List[Path] = []
    for p in sorted(shards_dir.iterdir()):
        if not p.is_file():
            continue
        n = p.name
        if not (n.endswith(".parquet") or n.endswith(".jsonl.gz") or n.endswith(".jsonl")):
            continue
        if n.startswith("shard_"):
            base.append(p)
        elif n.startswith("reconcile_full_"):
            rec.append(p)
    return base, rec


def apply_reconciliation_tombstones(base_shards: List[Path], reconcile_shards: List[Path]):
    """Merge base/incremental shards with periodic full-reconciliation shards using window-safe tombstones."""
    import pandas as pd

    cols = ["anon_user_hash", "subject_id", "status", "rating", "updated_at"]
    base_frames = [read_shard_dataframe(p) for p in base_shards]
    df_base = pd.concat(base_frames, ignore_index=True) if base_frames else pd.DataFrame(columns=cols)
    base_rows = len(df_base)

    purged_deleted_rows = 0
    reconciled_users = 0

    if reconcile_shards:
        rec_frames = [read_shard_dataframe(p) for p in sorted(reconcile_shards)]
        df_rec = pd.concat(rec_frames, ignore_index=True) if rec_frames else pd.DataFrame(columns=cols)
        if len(df_rec) > 0:
            df_rec = df_rec.sort_values("updated_at", kind="mergesort")
            df_rec = df_rec.drop_duplicates(subset=["anon_user_hash", "subject_id"], keep="last")

        rec_stats = df_rec.groupby("anon_user_hash").agg(
            _rec_min_ts=("updated_at", "min"),
            _rec_cnt=("subject_id", "count"),
        )
        reconciled_users = len(rec_stats)
        rec_user_set = set(rec_stats.index)
        new_pairs = set(zip(df_rec["anon_user_hash"].values, df_rec["subject_id"].values))

        in_rec_mask = df_base["anon_user_hash"].isin(rec_user_set)
        df_base_other = df_base[~in_rec_mask]
        df_base_rec = df_base[in_rec_mask]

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
                    keep_base_mask[idx_r] = False
                else:
                    is_capped = cnt_map[h] >= 350
                    if (not is_capped) or (ts_b[idx_r] >= min_ts_map[h]):
                        keep_base_mask[idx_r] = False
                        purged_deleted_rows += 1
                    else:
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


def build_versioned_dataset_snapshot(
    shards_dir_or_paths,
    catalog: Catalog,
    out_dir: Path,
    dataset_version: str,
    min_user_interactions: int = 3,
    min_timestamp_sec: Optional[int] = None,
    time_decay_half_life_years: Optional[float] = 3.0,
) -> Tuple[DatasetManifest, sp.csr_matrix, sp.csr_matrix]:
    """Merge interaction shards into an immutable, checksummed DatasetManifest + (pos_mat, neg_mat)."""
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(shards_dir_or_paths, Path) and shards_dir_or_paths.is_dir():
        base_shards, rec_shards = discover_shard_files(shards_dir_or_paths)
        if not base_shards and not rec_shards:
            raise ValueError(f"No shards found in {shards_dir_or_paths}")
        source_batches = [p.name for p in base_shards] + [p.name for p in rec_shards]
        df, tomb_stats = apply_reconciliation_tombstones(base_shards, rec_shards)
        raw_rows = int(tomb_stats["base_rows"])
    else:
        paths = [Path(p) for p in shards_dir_or_paths]
        if not paths:
            raise ValueError("No input interaction shards provided")
        source_batches = [p.name for p in paths]
        frames = [read_shard_dataframe(p) for p in paths]
        df = pd.concat(frames, ignore_index=True)
        raw_rows = len(df)
        df = df.sort_values("updated_at", kind="mergesort")
        df = df.drop_duplicates(subset=["anon_user_hash", "subject_id"], keep="last")

    dedup_rows = len(df)
    if min_timestamp_sec is not None:
        df = df[df["updated_at"] >= min_timestamp_sec]

    max_sid = max(int(df["subject_id"].max()), int(catalog.idx_to_id.max())) if len(df) > 0 else int(catalog.idx_to_id.max())
    sid_to_idx = np.full(max_sid + 1, -1, dtype=np.int32)
    for idx, sid in enumerate(catalog.idx_to_id):
        sid_to_idx[int(sid)] = idx
    sids = df["subject_id"].values.astype(np.int64)
    mapped = np.where((sids >= 0) & (sids <= max_sid), sid_to_idx[np.clip(sids, 0, max_sid)], -1)
    valid = mapped >= 0
    valid[valid] &= catalog.non_nsfw_mask[mapped[valid]]

    df = df.loc[valid].copy()
    df["item_idx"] = mapped[valid]
    mapped_non_nsfw_rows = len(df)

    st_arr = df["status"].values.astype(np.int8)
    rt_arr = df["rating"].values.astype(np.int8)
    ts_arr = df["updated_at"].values.astype(np.int64)

    weights = compute_preference_weights(st_arr, rt_arr, ts_arr, half_life_years=time_decay_half_life_years)
    is_neg = (st_arr == STATUS_DROPPED) | ((rt_arr >= 1) & (rt_arr <= 4))
    is_pos = weights > 0

    df["weight"] = weights
    df["is_pos"] = is_pos
    df["is_neg"] = is_neg

    # Keep users with >= min_user_interactions positive interactions
    pos_counts = df.loc[df["is_pos"]].groupby("anon_user_hash").size()
    valid_users = set(pos_counts[pos_counts >= min_user_interactions].index)
    df = df[df["anon_user_hash"].isin(valid_users)].copy()

    u_final, _ = pd.factorize(df["anon_user_hash"], sort=True)
    n_users = int(u_final.max()) + 1 if len(u_final) > 0 else 0
    df["u_idx"] = u_final.astype(np.int32)

    df_pos = df[df["is_pos"]]
    pos_mat = sp.csr_matrix(
        (df_pos["weight"].values.astype(np.float32), (df_pos["u_idx"].values, df_pos["item_idx"].values.astype(np.int32))),
        shape=(n_users, catalog.n_items),
        dtype=np.float32,
    )
    df_neg = df[df["is_neg"]]
    neg_mat = sp.csr_matrix(
        (np.ones(len(df_neg), dtype=np.float32), (df_neg["u_idx"].values, df_neg["item_idx"].values.astype(np.int32))),
        shape=(n_users, catalog.n_items),
        dtype=np.float32,
    )

    pos_path = out_dir / "train_ui.npz"
    neg_path = out_dir / "train_ui_neg.npz"
    sp.save_npz(pos_path, pos_mat)
    sp.save_npz(neg_path, neg_mat)

    item_nnz = np.diff(pos_mat.tocsc().indptr)
    max_ts = int(df["updated_at"].max()) if len(df) > 0 else 0
    min_ts = int(df["updated_at"].min()) if len(df) > 0 else 0
    max_year = time.gmtime(max_ts).tm_year if max_ts > 0 else 2026
    recent_cutoff_date = f"{max_year - 2:04d}-01-01"
    recent_items = [s.idx for s in catalog.subjects if not s.nsfw and s.date >= recent_cutoff_date and s.rating_total >= 100]
    recent_cov = sum(1 for i in recent_items if item_nnz[i] >= 5) / max(1, len(recent_items))

    sz_p, sha_p = file_sha256(pos_path)
    sz_n, sha_n = file_sha256(neg_path)
    manifest = DatasetManifest(
        schema_version=SCHEMA_VERSION,
        dataset_version=dataset_version,
        created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        catalog_vector_version=catalog.vector_version,
        catalog_base_sha256=catalog.base_sha256,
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
        artifacts={
            "train_ui.npz": {"bytes": sz_p, "sha256": sha_p},
            "train_ui_neg.npz": {"bytes": sz_n, "sha256": sha_n},
        },
    )
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(asdict(manifest), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest, pos_mat, neg_mat
