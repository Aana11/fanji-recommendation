"""Pure-NumPy user preference weighting and fast ranking utilities (zero PyTorch)."""
from __future__ import annotations

from typing import List, Set, Tuple

import numpy as np

from .constants import STATUS_COLLECT, STATUS_DOING, STATUS_DROPPED, STATUS_ON_HOLD, STATUS_WISH


def build_user_vector(
    n_items: int,
    history: List[Tuple[int, int, float]],
    mode: str = "weighted",
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert user history [(item_idx, status, rating), ...] into sparse (indices, weights)."""
    idxs: List[int] = []
    vals: List[float] = []
    for idx, status, rating in history:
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
        vals.append(float(w))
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
