"""Pure-NumPy user preference weighting and fast ranking utilities (zero PyTorch)."""
from __future__ import annotations

from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from .constants import STATUS_COLLECT, STATUS_DOING, STATUS_DROPPED, STATUS_ON_HOLD, STATUS_WISH


def normalize_timestamp_sec(raw_ts: float) -> float:
    """Normalize epoch seconds or milliseconds into finite epoch seconds (0.0 if unknown/invalid)."""
    try:
        t = float(raw_ts)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not np.isfinite(t) or t <= 0.0:
        return 0.0
    if 1e11 <= t < 1e15:
        return t / 1000.0
    if t >= 1e15:
        return 0.0
    return t


def relative_recency(
    history_size: int,
    timestamps: Optional[Sequence[float]],
    now_ts: Optional[float],
    half_life_years: float,
    floor: float = 0.0,
) -> Optional[np.ndarray]:
    """Positive preference decay relative to the user's latest known valid activity timestamp.

    - Auto-normalizes epoch milliseconds to seconds on both `timestamps` and `now_ts`.
    - Unknown (<=0), invalid, or future (>now_ts) timestamps retain weight 1.0.
    - Dormant users are never discounted purely for elapsed calendar time since last activity.
    - Returns None when disabled or when no valid known timestamp exists.
    """
    if (
        history_size <= 0
        or timestamps is None
        or len(timestamps) != history_size
        or now_ts is None
        or not np.isfinite(half_life_years)
        or half_life_years <= 0.0
        or not (0.0 <= floor <= 1.0)
    ):
        return None
    now_sec = normalize_timestamp_sec(now_ts)
    if now_sec <= 0.0:
        return None
    raw = np.asarray(timestamps, dtype=np.float64)
    finite_pos = np.isfinite(raw) & (raw > 0.0) & (raw < 1e15)
    t = np.zeros(history_size, dtype=np.float64)
    if np.any(finite_pos):
        vals = raw[finite_pos]
        t[finite_pos] = np.where(vals >= 1e11, vals / 1000.0, vals)
    known = (t > 0.0) & (t <= now_sec)
    if not known.any():
        return None
    ages = (float(t[known].max()) - t[known]) / (365.25 * 86400.0)
    out = np.ones(history_size, dtype=np.float32)
    out[known] = (floor + (1.0 - floor) * np.exp2(-ages / half_life_years)).astype(np.float32)
    return out


def build_user_vector(
    n_items: int,
    history: List[Tuple[int, int, float]],
    mode: str = "weighted",
    recency: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert user history [(item_idx, status, rating), ...] into sparse (indices, weights)."""
    idxs: List[int] = []
    vals: List[float] = []
    for pos, (idx, status, rating) in enumerate(history):
        if idx < 0 or idx >= n_items:
            continue
        if status == STATUS_DROPPED:
            continue
        if status == STATUS_ON_HOLD:
            if rating >= 7:
                w = 0.25
            else:
                continue
        elif status == STATUS_WISH:
            w = 0.35 if mode == "weighted" else 0.5
        elif status == STATUS_DOING:
            if 0 < rating <= 4:
                continue
            w = (0.75 if rating <= 0 else 0.75 * (0.4 + 0.1 * rating)) if mode == "weighted" else 1.0
        elif status == STATUS_COLLECT:
            if 0 < rating <= 4:
                continue
            if mode == "weighted":
                if rating <= 0:
                    w = 0.85
                elif rating <= 6:
                    w = 0.35
                else:
                    w = {7: 0.80, 8: 1.00, 9: 1.25, 10: 1.50}.get(int(round(rating)), 1.0)
            else:
                w = 1.0
        else:
            continue
        idxs.append(int(idx))
        vals.append(float(w) if recency is None else float(w * recency[pos]))
    if not idxs:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    return np.array(idxs, dtype=np.int32), np.array(vals, dtype=np.float32)


def build_negative_indices(history: List[Tuple[int, int, float]], n_items: int = 0) -> np.ndarray:
    """Return item indices with explicit negative signal (DROPPED or rating 1..4)."""
    neg = [
        int(idx)
        for idx, st, r in history
        if (idx >= 0 and (n_items <= 0 or idx < n_items)) and (st == STATUS_DROPPED or (1.0 <= r <= 4.0))
    ]
    return np.array(neg, dtype=np.int32) if neg else np.empty(0, dtype=np.int32)


def top_tail_norm(scores: np.ndarray, valid_mask: np.ndarray, base_pct: float = 90.0) -> np.ndarray:
    """Fast O(N) top-tail normalization using np.partition."""
    out = np.zeros_like(scores, dtype=np.float32)
    vals = scores[valid_mask]
    n = len(vals)
    if n < 10:
        return out
    k_lo = min(n - 1, max(0, int(round((base_pct / 100.0) * (n - 1)))))
    lo = float(np.partition(vals, k_lo)[k_lo])
    hi = float(vals.max())
    if hi - lo <= 1e-8:
        return out
    out[valid_mask] = np.clip((vals - lo) / (hi - lo), -0.2, 1.0).astype(np.float32)
    return out


def top_k_indices(scores: np.ndarray, valid_mask: np.ndarray, k: int) -> np.ndarray:
    """Return top-k indices sorted descending with deterministic tie-breaking."""
    sc = np.where(valid_mask, scores, -1e18)
    k_eff = min(k, len(sc))
    if k_eff <= 0:
        return np.empty(0, dtype=np.int32)
    idx = np.argpartition(sc, -k_eff)[-k_eff:]
    return idx[np.argsort(-sc[idx], kind="mergesort")].astype(np.int32)


def round_robin_union(channels: List[Tuple[np.ndarray, int]], budget: int) -> np.ndarray:
    """Fair round-robin union of multi-channel candidate lists capped at `budget`."""
    selected: List[int] = []
    seen: Set[int] = set()
    ptrs = [0] * len(channels)
    limits = [min(len(arr), lim) for arr, lim in channels]
    while len(selected) < budget:
        progressed = False
        for ci, (arr, _) in enumerate(channels):
            while ptrs[ci] < limits[ci]:
                cand = int(arr[ptrs[ci]])
                ptrs[ci] += 1
                if cand not in seen:
                    seen.add(cand)
                    selected.append(cand)
                    progressed = True
                    break
            if len(selected) >= budget:
                break
        if not progressed:
            break
    return np.array(selected, dtype=np.int32)
