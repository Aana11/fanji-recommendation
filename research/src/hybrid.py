"""Hybrid Recommendation Fusion (Collaborative Filtering + Core 2.3 Content Semantic).

Distribution-calibrated, top-tail-preserving fusion:
- Uses per-user top-tail min-max normalization over [p90, max] of UNSEEN eligible candidates,
  preserving 100% of heavy-tailed CF score resolution (no upper-tail clipping!).
- User-side confidence gate smoothly shifts ultra-cold users (<5 CF items) toward Core 2.3.
- Item-side confidence gate & zero-CF new-item bridge rescues brand-new (post-2023) anime
  via Core 2.3 EmbeddingGemma 256D semantic + quality scores.
- Supports single-CF + Core 2.3, Dual-CF (e.g. EASE^R + Mult-VAE / ALS) + Core 2.3, and RRF.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .catalog import Catalog
from .core23_baseline import Core23Engine, Core23Profile


def _top_tail_norm(scores: np.ndarray, valid_mask: np.ndarray, base_pct: float = 90.0) -> np.ndarray:
    """Map [p_base, max] of valid candidates linearly into [0, 1], keeping top-tail gaps intact."""
    out = np.zeros_like(scores, dtype=np.float32)
    vals = scores[valid_mask]
    if len(vals) < 10:
        return out
    lo = float(np.percentile(vals, base_pct))
    hi = float(vals.max())
    span = hi - lo
    if span <= 1e-8:
        return out
    normed = (vals - lo) / span
    out[valid_mask] = np.clip(normed, -0.25, 1.0).astype(np.float32)
    return out


def fuse_scores_adaptive(
    cf_scores: np.ndarray,
    c23_scores: np.ndarray,
    item_train_counts: np.ndarray,
    n_user_cf_items: int,
    catalog: Catalog,
    seen_mask: Optional[np.ndarray] = None,
    cf_weight: float = 0.85,
    user_tau: float = 2.0,
    item_tau: float = 0.5,
    new_item_scale: float = 0.65,
    cf_scores_secondary: Optional[np.ndarray] = None,
    secondary_ratio: float = 0.0,
) -> np.ndarray:
    """Calibrated top-tail-preserving adaptive fusion of CF + Core 2.3."""
    valid_all = catalog.non_nsfw_mask.copy()
    if seen_mask is not None:
        valid_all &= ~seen_mask

    cf_active = valid_all & (item_train_counts > 0) & (cf_scores > -1e8)
    cf_norm = _top_tail_norm(cf_scores, cf_active, base_pct=90.0)

    if cf_scores_secondary is not None and secondary_ratio > 0.0:
        cf2_active = valid_all & (item_train_counts > 0) & (cf_scores_secondary > -1e8)
        cf2_norm = _top_tail_norm(cf_scores_secondary, cf2_active, base_pct=90.0)
        cf_norm = (1.0 - secondary_ratio) * cf_norm + secondary_ratio * cf2_norm

    c23_norm = _top_tail_norm(c23_scores, valid_all, base_pct=90.0)

    # User confidence gate: strong CF once user has >=5 items; smooth fallback for ultra-cold (0..4 items)
    g_user = float(n_user_cf_items) / (float(n_user_cf_items) + user_tau) if user_tau > 0 else (1.0 if n_user_cf_items > 0 else 0.0)

    # Item confidence gate: 0 for brand-new zero-CF items, quickly approaches 1 for >=10 interactions
    log_cnt = np.log1p(item_train_counts.astype(np.float32))
    g_item = log_cnt / (log_cnt + item_tau) if item_tau > 0 else (item_train_counts > 0).astype(np.float32)

    w_cf = cf_weight * g_user * g_item
    fused = w_cf * cf_norm + (1.0 - w_cf) * c23_norm

    # Calibrated bridge for zero-interaction new items (e.g. post-2023 anime):
    # Without explicit scaling, (1 - 0) * c23_norm would have max=1.0 vs warm fused max~0.85,
    # over-boosting new items; new_item_scale calibrates their peak relative to warm CF candidates!
    is_new = valid_all & (item_train_counts == 0)
    if np.any(is_new):
        fused[is_new] = new_item_scale * c23_norm[is_new]

    return fused.astype(np.float32)


def fuse_rrf(
    cf_ranked: List[Tuple[int, float]],
    c23_ranked: List[Tuple[int, float]],
    w_cf: float = 0.80,
    w_c23: float = 0.20,
    k_rrf: float = 30.0,
    top_k: int = 20,
) -> List[Tuple[int, float]]:
    """Reciprocal Rank Fusion over franchise-collapsed candidate lists."""
    scores: Dict[int, float] = {}
    for rank, (idx, _) in enumerate(cf_ranked, start=1):
        scores[idx] = scores.get(idx, 0.0) + w_cf / (k_rrf + rank)
    for rank, (idx, _) in enumerate(c23_ranked, start=1):
        scores[idx] = scores.get(idx, 0.0) + w_c23 / (k_rrf + rank)
    ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return ordered[:top_k]


def recommend_hybrid(
    catalog: Catalog,
    core23: Core23Engine,
    history: List[Tuple[int, int, float]],
    cf_scores: np.ndarray,
    item_train_counts: np.ndarray,
    top_k: int = 20,
    cf_weight: float = 0.85,
    user_tau: float = 2.0,
    item_tau: float = 0.5,
    new_item_scale: float = 0.65,
    use_mmr: bool = True,
    mmr_lambda: float = 0.90,
    seed: int = 42,
    allowed_item_mask: Optional[np.ndarray] = None,
    c23_scores: Optional[np.ndarray] = None,
    profile: Optional[Core23Profile] = None,
    cf_scores_secondary: Optional[np.ndarray] = None,
    secondary_ratio: float = 0.0,
) -> List[Tuple[int, float]]:
    """Full Core 3.0 hybrid recommendation: calibrated adaptive fusion -> franchise collapse -> optional MMR."""
    if profile is None:
        profile = core23.build_profile(history)
    if c23_scores is None:
        c23_scores = core23.score_all(profile, seed=seed)

    # Mask already-seen items BEFORE computing top-tail normalization so watched anime don't skew max!
    seen_mask = np.zeros(catalog.n_items, dtype=bool)
    entered_sks = catalog.entered_series_keys(history)
    for idx, status, _ in history:
        seen_mask[idx] = True
    for sk in entered_sks:
        for idx in catalog.series_to_indices.get(sk, ()):
            seen_mask[idx] = True

    n_cf_items = sum(
        1 for idx, status, rating in history
        if status in (1, 2, 3) and (rating == 0 or rating >= 5) and item_train_counts[idx] > 0
    )

    fused = fuse_scores_adaptive(
        cf_scores=cf_scores,
        c23_scores=c23_scores,
        item_train_counts=item_train_counts,
        n_user_cf_items=n_cf_items,
        catalog=catalog,
        seen_mask=seen_mask,
        cf_weight=cf_weight,
        user_tau=user_tau,
        item_tau=item_tau,
        new_item_scale=new_item_scale,
        cf_scores_secondary=cf_scores_secondary,
        secondary_ratio=secondary_ratio,
    )

    pool = 50 if use_mmr else top_k
    collapsed = catalog.collapse_and_filter_scores(
        fused, history, top_k=pool, exclude_wish=True, allowed_item_mask=allowed_item_mask
    )
    if not use_mmr or len(collapsed) <= 1:
        return collapsed[:top_k]

    vals = np.array([sc for _, sc in collapsed], dtype=np.float64)
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax - vmin > 1e-8:
        scaled = [(idx, float((sc - vmin) / (vmax - vmin))) for idx, sc in collapsed]
    else:
        scaled = collapsed

    return core23.mmr_diversify(scaled, profile, top_k=top_k, mmr_lambda=mmr_lambda)
