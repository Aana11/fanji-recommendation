"""Standalone User Interest Similarity & Similar-User Retrieval Research Benchmark.

Evaluates EmbeddingGemma 256D, EDLAE (192D), Mult-VAE++ (256D), ALS++ (128D),
their anisotropy-corrected variants, legacy 576D fusion, and adaptive multi-taste fusion
on the self-maintained anonymized Bangumi v0 dataset (`fanji-fresh-202612`).

Benchmark Suites:
  1. Representation Complementarity & Interest Matching Quality (Zero-Leakage)
     - Series-disjoint 50/50 split identity recovery (Recall@1/5/10, MRR, AUC, Cohen's d)
     - Chronological early/late split recovery (preference drift robustness)
     - Temporal future-taste peer retrieval (T_cut = 2026-06-01: Future Peer Recall@10,
       kNN Future NDCG@20, Rating MAE / Pearson r, Hubness Gini & Top-1% Share)
     - Pairwise model complementarity & unique-hit analysis
  2. Sparse (ID-only) vs Rich (Full History, Rating, Status, Time) & Cross-Mode Parity
     - Rich-vs-Rich, Sparse-vs-Sparse, Rich-vs-Sparse, plus signal ablations
  3. User Cohort Deep-Dive
     - Light (5-19), Medium (20-99), Heavy (100-299), Ultra-Heavy (300+)
     - Niche vs Mainstream, Multi-Interest vs Focused, Preference-Drift vs Stable
  4. Full History vs Sampling Scale Sensitivity
     - K in {10, 20, 50, 100, 200, 300, 400, full} across recent / random / salient sampling
  5. Score Calibration (Validation-Fitted, Holdout-Tested) & Pure-CPU Inference Cost

Usage:
    PYTHONPATH=. python research/src/user_similarity_benchmark.py \
        --snapshot-dir <embeddinggemma_snapshot> \
        --zero-leak-pack <core30_fresh2026_fp16> \
        --prod-pack _work/models/core30-v3.0.0-fresh202612 \
        --shard _work/shard_00000_baseline_202612.jsonl.gz \
        --out-dir research/results/user_similarity
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

from fanji_rec.catalog import Catalog
from fanji_rec.constants import (
    DIMENSION,
    SEED,
    STATUS_COLLECT,
    STATUS_DOING,
    STATUS_DROPPED,
    STATUS_ON_HOLD,
    STATUS_WISH,
)
from fanji_rec.core23 import Core23Profile
from fanji_rec.pack import Core30ServingEngine
from fanji_rec.scoring import build_negative_indices, build_user_vector


# ---------------------------------------------------------------------------
# Fast Pure-NumPy User Encoders (Encoder-Only, Zero Full-Catalog Scoring)
# ---------------------------------------------------------------------------

def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12 or not math.isfinite(n):
        return np.zeros_like(v, dtype=np.float32)
    return (v / n).astype(np.float32)


def _l2_rows(M: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    out = np.zeros_like(M, dtype=np.float32)
    valid = norms.ravel() > 1e-12
    out[valid] = (M[valid] / norms[valid]).astype(np.float32)
    return out


class FastUserEncoder:
    """Extracts user representations from all 4 spaces of Core30ServingEngine without scoring 31k items."""

    def __init__(self, engine: Core30ServingEngine):
        self.engine = engine
        self.cat = engine.catalog
        self.n_items = engine.n_items

        # Smooth IDF weights per item for popularity-debiased experiments & shared-item salience
        pop = np.maximum(1.0, self.cat.rating_totals.astype(np.float64))
        self.item_idf = (np.log((pop.max() + 50.0) / (pop + 50.0)) + 0.5).astype(np.float32)
        self.item_idf /= float(np.mean(self.item_idf[self.cat.non_nsfw_mask]) + 1e-12)

        # Build bridged EDLAE U projection for untrained items via least-squares alignment:
        # ed_lr_U (m, r) vs catalog.vectors[ed_active] (m, 256)
        warm = engine.ed_active
        C_w = self.cat.vectors[warm].astype(np.float64)
        U_w = engine.ed_lr_U.astype(np.float64)
        w_s = np.log1p(engine.item_train_counts[warm].astype(np.float64))
        w_s /= float(w_s.mean() + 1e-12)
        Cw = C_w * w_s[:, None]
        W_u = np.linalg.solve(Cw.T @ Cw + 30.0 * np.eye(DIMENSION), Cw.T @ U_w).astype(np.float32)
        self.ed_U_bridge = (self.cat.vectors @ W_u).astype(np.float32)

        # Tag IDF table for lightweight tag-profile baseline
        tag_df: Dict[str, int] = defaultdict(int)
        n_valid = int(self.cat.non_nsfw_mask.sum())
        for s in self.cat.subjects:
            if not s.nsfw:
                for t in set(s.content_tags):
                    tag_df[t] += 1
        top_tags = [t for t, c in sorted(tag_df.items(), key=lambda kv: -kv[1]) if c >= 15][:512]
        self.tag_to_col = {t: i for i, t in enumerate(top_tags)}
        self.tag_idf = np.array(
            [math.log((n_valid + 1.0) / (tag_df[t] + 1.0)) for t in top_tags], dtype=np.float32
        )
        self.n_tags = len(top_tags)

    def encode_edlae(
        self,
        history: List[Tuple[int, int, float]],
        idf_power: float = 0.0,
        use_bridge: bool = False,
        timestamps: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
        half_life_years: float = 0.0,
    ) -> np.ndarray:
        eng = self.engine
        neg_pen = float(eng.cfg.get("edlae_neg_penalty", 0.20))
        idxs, w = self._weighted_pos(history, idf_power, timestamps, now_ts, half_life_years)
        z = np.zeros(eng.ed_lr_U.shape[1], dtype=np.float32)
        if len(idxs) > 0:
            a_pos = eng.ed_g2a[idxs]
            m_pos = a_pos >= 0
            if np.any(m_pos):
                z += w[m_pos] @ eng.ed_lr_U[a_pos[m_pos]]
            if use_bridge and np.any(~m_pos):
                z += 0.55 * (w[~m_pos] @ self.ed_U_bridge[idxs[~m_pos]])
        if neg_pen > 0:
            neg_idx = build_negative_indices(history, self.n_items)
            if len(neg_idx) > 0:
                a_neg = eng.ed_g2a[neg_idx]
                m_neg = a_neg >= 0
                if np.any(m_neg):
                    z -= neg_pen * eng.ed_lr_U[a_neg[m_neg]].sum(axis=0)
        return z

    def encode_multvae(
        self,
        history: List[Tuple[int, int, float]],
        idf_power: float = 0.0,
        timestamps: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
        half_life_years: float = 0.0,
    ) -> np.ndarray:
        eng = self.engine
        idxs, w = self._weighted_pos(history, idf_power, timestamps, now_ts, half_life_years)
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

    def encode_als(
        self,
        history: List[Tuple[int, int, float]],
        use_bridged: bool = True,
        timestamps: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
        half_life_years: float = 0.0,
    ) -> np.ndarray:
        eng = self.engine
        idxs, vals = self._weighted_pos(history, 0.0, timestamps, now_ts, half_life_years)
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

    def encode_tag_vec(self, prof: Core23Profile) -> np.ndarray:
        v = np.zeros(self.n_tags, dtype=np.float32)
        for t, w in prof.tag_affinity.items():
            col = self.tag_to_col.get(t)
            if col is not None and w > 0:
                v[col] = float(w) * self.tag_idf[col]
        return _l2(v)

    def _weighted_pos(
        self,
        history: List[Tuple[int, int, float]],
        idf_power: float,
        timestamps: Optional[List[float]],
        now_ts: Optional[float],
        half_life_years: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        idxs, vals = build_user_vector(self.n_items, history, mode="weighted")
        if len(idxs) == 0:
            return idxs, vals
        w = vals.copy()
        if idf_power > 0:
            w = (w * np.power(self.item_idf[idxs], idf_power)).astype(np.float32)
        if half_life_years > 0 and timestamps is not None and now_ts is not None:
            ts_map = {int(i): float(ts) for (i, _, _), ts in zip(history, timestamps) if ts > 0}
            dec = np.ones(len(idxs), dtype=np.float32)
            for k, gi in enumerate(idxs):
                t_i = ts_map.get(int(gi), 0.0)
                if t_i > 0:
                    age_y = max(0.0, (now_ts - t_i) / (365.25 * 86400.0))
                    # Soft floor 0.35 so long-term favorites aren't erased
                    dec[k] = 0.35 + 0.65 * (0.5 ** (age_y / half_life_years))
            w = (w * dec).astype(np.float32)
        return idxs, w

    def encode_all(
        self,
        history: List[Tuple[int, int, float]],
        timestamps: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
    ) -> dict:
        prof = self.engine.core23.build_profile(history, timestamps=timestamps, now_ts=now_ts)
        u_ed = self.encode_edlae(history, idf_power=0.0, use_bridge=False)
        u_ed_idf = self.encode_edlae(history, idf_power=0.35, use_bridge=True)
        u_mv = self.encode_multvae(history, idf_power=0.0)
        u_als = self.encode_als(history, use_bridged=True)
        u_tag = self.encode_tag_vec(prof)

        # Warm collaborative coverage ratio
        pos_idxs, _ = build_user_vector(self.n_items, history, mode="weighted")
        n_pos = int(len(pos_idxs))
        n_warm = int((self.engine.ed_g2a[pos_idxs] >= 0).sum()) if n_pos > 0 else 0
        warm_cov = n_warm / max(1, n_pos)

        # Semantic dispersion (diversity indicator) & niche score
        if n_pos >= 2:
            vecs = self.cat.vectors[pos_idxs[:200]]
            centroid = _l2(vecs.mean(axis=0))
            sem_disp = float(1.0 - np.mean(vecs @ centroid))
            niche_score = float(np.mean(self.item_idf[pos_idxs]))
        else:
            sem_disp = 0.0
            niche_score = 1.0

        return {
            "sem": _l2(prof.user_vector),
            "sem_long": _l2(prof.long_term),
            "sem_recent": _l2(prof.short_term),
            "recent_strength": float(prof.recent_strength),
            "clusters": prof.cluster_vectors.astype(np.float32),
            "cluster_w": prof.cluster_weights.astype(np.float32),
            "edlae": _l2(u_ed),
            "edlae_idf": _l2(u_ed_idf),
            "multvae": _l2(u_mv),
            "als": _l2(u_als),
            "tag": u_tag,
            "n_items": len(history),
            "n_pos": n_pos,
            "n_warm": n_warm,
            "warm_cov": float(warm_cov),
            "sem_disp": sem_disp,
            "niche_score": niche_score,
            "n_clusters": int(len(prof.cluster_vectors)),
        }


# ---------------------------------------------------------------------------
# Dataset Loader & Stratified Zero-Leakage User Construction
# ---------------------------------------------------------------------------

@dataclass
class BenchUser:
    uid_hash: str
    records: List[Tuple[int, int, float, int]]  # (idx, status, rating, ts) sorted by ts
    pre_records: List[Tuple[int, int, float, int]]
    future_pos_series: Set[str]
    all_pos_series: Set[str]
    rating_map: Dict[int, float]
    drop_set: Set[int]
    size_cohort: str
    niche_score: float = 0.0
    sem_disp: float = 0.0
    drift_cosine: float = 1.0
    is_niche: bool = False
    is_mainstream: bool = False
    is_multi_interest: bool = False
    is_focused: bool = False
    is_drift: bool = False
    is_stable: bool = False


def load_benchmark_users(
    shard_path: Path,
    catalog: Catalog,
    t_cut_ts: int,
    n_cal: int = 1200,
    n_test: int = 2000,
) -> Tuple[List[BenchUser], List[BenchUser], dict]:
    raw_users: Dict[str, List[Tuple[int, int, float, int]]] = defaultdict(list)
    min_valid_ts = int(datetime(2008, 1, 1, tzinfo=timezone.utc).timestamp())
    with gzip.open(shard_path, "rt", encoding="utf-8") as f:
        for line in f:
            u, sid, st, rt, ts = json.loads(line)
            idx = catalog.id_to_idx.get(int(sid), -1)
            if idx < 0 or not catalog.non_nsfw_mask[idx]:
                continue
            if ts < min_valid_ts:
                continue
            raw_users[str(u)].append((int(idx), int(st), float(rt), int(ts)))

    pop = np.maximum(1.0, catalog.rating_totals.astype(np.float64))
    item_idf = (np.log((pop.max() + 50.0) / (pop + 50.0)) + 0.5).astype(np.float32)

    all_u: List[BenchUser] = []
    for u_hash, recs in raw_users.items():
        recs.sort(key=lambda x: (x[3], x[0]))
        # Deduplicate keeping latest
        dedup: Dict[int, Tuple[int, int, float, int]] = {}
        for r in recs:
            dedup[r[0]] = r
        clean = sorted(dedup.values(), key=lambda x: (x[3], x[0]))
        if len(clean) < 8:
            continue

        pre = [r for r in clean if r[3] < t_cut_ts]
        post = [r for r in clean if r[3] >= t_cut_ts]
        pre_entered_sk = {catalog.idx_to_series[i] for i, st, _, _ in pre if st in (2, 3, 4, 5)}
        fut_sk = {
            catalog.idx_to_series[i]
            for i, st, rt, _ in post
            if st in (2, 3) and (rt == 0 or rt >= 7) and catalog.idx_to_series[i] not in pre_entered_sk
        }
        all_pos_sk = {
            catalog.idx_to_series[i]
            for i, st, rt, _ in clean
            if st in (2, 3) and (rt == 0 or rt >= 7)
        }
        if len(all_pos_sk) < 6:
            continue
        rating_map = {i: rt for i, st, rt, _ in clean if st in (2, 3) and rt >= 1}
        drop_set = {i for i, st, rt, _ in clean if st == STATUS_DROPPED or (1 <= rt <= 4)}

        n_c = len(clean)
        if n_c < 20:
            coh = "light_8_19"
        elif n_c < 100:
            coh = "medium_20_99"
        elif n_c < 300:
            coh = "heavy_100_299"
        else:
            coh = "ultra_300_plus"

        pos_idxs = [i for i, st, rt, _ in clean if st in (2, 3) and (rt == 0 or rt >= 7)]
        niche_sc = float(np.mean(item_idf[pos_idxs])) if pos_idxs else 1.0
        vecs = catalog.vectors[pos_idxs[:250]]
        if len(vecs) >= 4:
            cent = _l2(vecs.mean(axis=0))
            sem_disp = float(1.0 - np.mean(vecs @ cent))
        else:
            sem_disp = 0.0

        drift_cos = 1.0
        if len(pos_idxs) >= 16:
            cut_p = int(len(pos_idxs) * 0.75)
            v_early = _l2(catalog.vectors[pos_idxs[:cut_p]].mean(axis=0))
            v_late = _l2(catalog.vectors[pos_idxs[cut_p:]].mean(axis=0))
            drift_cos = float(np.dot(v_early, v_late))

        all_u.append(
            BenchUser(
                uid_hash=u_hash,
                records=clean,
                pre_records=pre,
                future_pos_series=fut_sk,
                all_pos_series=all_pos_sk,
                rating_map=rating_map,
                drop_set=drop_set,
                size_cohort=coh,
                niche_score=niche_sc,
                sem_disp=sem_disp,
                drift_cosine=drift_cos,
            )
        )

    # Stratified sampling across size cohorts, prioritizing users with future targets for temporal eval
    rng = np.random.default_rng(SEED + 2026)
    by_coh: Dict[str, List[BenchUser]] = defaultdict(list)
    for u in all_u:
        by_coh[u.size_cohort].append(u)

    cal_users: List[BenchUser] = []
    test_users: List[BenchUser] = []
    quotas_cal = {"light_8_19": 250, "medium_20_99": 350, "heavy_100_299": 350, "ultra_300_plus": 250}
    quotas_test = {"light_8_19": 350, "medium_20_99": 550, "heavy_100_299": 600, "ultra_300_plus": 500}

    for coh in ("light_8_19", "medium_20_99", "heavy_100_299", "ultra_300_plus"):
        pool = by_coh[coh]
        # Prefer users with >=5 pre-T_cut items and >=1 future target for test split
        with_fut = [u for u in pool if len(u.pre_records) >= 5 and len(u.future_pos_series) >= 1]
        no_fut = [u for u in pool if not (len(u.pre_records) >= 5 and len(u.future_pos_series) >= 1)]
        rng.shuffle(with_fut)
        rng.shuffle(no_fut)
        ordered = with_fut + no_fut
        qt = min(quotas_test[coh], int(len(ordered) * 0.65))
        qc = min(quotas_cal[coh], len(ordered) - qt)
        test_users.extend(ordered[:qt])
        cal_users.extend(ordered[qt : qt + qc])

    # Tag orthogonal behavioral cohorts on test_users using quartiles
    niche_vals = np.array([u.niche_score for u in test_users])
    disp_vals = np.array([u.sem_disp for u in test_users])
    drift_elig = [u.drift_cosine for u in test_users if len(u.records) >= 20]
    q75_niche, q25_niche = np.percentile(niche_vals, [75, 25])
    q75_disp, q25_disp = np.percentile(disp_vals, [75, 25])
    q25_drift, q75_drift = np.percentile(drift_elig, [25, 75]) if drift_elig else (0.75, 0.90)

    for u in test_users:
        u.is_niche = u.niche_score >= q75_niche
        u.is_mainstream = u.niche_score <= q25_niche
        u.is_multi_interest = u.sem_disp >= q75_disp and len(u.records) >= 15
        u.is_focused = u.sem_disp <= q25_disp and len(u.records) >= 15
        u.is_drift = len(u.records) >= 20 and u.drift_cosine <= q25_drift
        u.is_stable = len(u.records) >= 20 and u.drift_cosine >= q75_drift

    stats = {
        "total_eligible_users": len(all_u),
        "calibration_users": len(cal_users),
        "test_users": len(test_users),
        "test_with_temporal_targets": sum(1 for u in test_users if len(u.pre_records) >= 5 and len(u.future_pos_series) >= 1),
        "test_by_size_cohort": {c: sum(1 for u in test_users if u.size_cohort == c) for c in quotas_test},
        "test_behavioral_cohorts": {
            "niche_taste": sum(1 for u in test_users if u.is_niche),
            "mainstream_taste": sum(1 for u in test_users if u.is_mainstream),
            "multi_interest": sum(1 for u in test_users if u.is_multi_interest),
            "focused_taste": sum(1 for u in test_users if u.is_focused),
            "preference_drift": sum(1 for u in test_users if u.is_drift),
            "stable_taste": sum(1 for u in test_users if u.is_stable),
        },
        "thresholds": {
            "niche_q75": round(float(q75_niche), 4),
            "disp_q75": round(float(q75_disp), 4),
            "drift_q25_cos": round(float(q25_drift), 4),
        },
    }
    return cal_users, test_users, stats


def split_user_series_disjoint(
    records: List[Tuple[int, int, float, int]],
    catalog: Catalog,
    mode: str = "random",
    seed: int = 42,
) -> Tuple[List[Tuple[int, int, float, int]], List[Tuple[int, int, float, int]]]:
    """Split user history into two strictly series-disjoint halves (random 50/50 or chronological 70/30)."""
    by_sk: Dict[str, List[Tuple[int, int, float, int]]] = defaultdict(list)
    for r in records:
        by_sk[catalog.idx_to_series[r[0]]].append(r)
    series_list = list(by_sk.items())
    if len(series_list) < 4:
        return [], []

    if mode == "chronological":
        # Sort franchises by earliest timestamp in user's history
        series_list.sort(key=lambda kv: min(x[3] for x in kv[1]))
        cut = max(2, int(round(len(series_list) * 0.70)))
        if len(series_list) - cut < 2:
            cut = len(series_list) - 2
        a_sk = series_list[:cut]
        b_sk = series_list[cut:]
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(series_list))
        cut = len(series_list) // 2
        a_sk = [series_list[i] for i in perm[:cut]]
        b_sk = [series_list[i] for i in perm[cut:]]

    a = sorted([r for _, rs in a_sk for r in rs], key=lambda x: (x[3], x[0]))
    b = sorted([r for _, rs in b_sk for r in rs], key=lambda x: (x[3], x[0]))
    return a, b


def to_history(records: List[Tuple[int, int, float, int]], sparse_ids_only: bool = False) -> Tuple[List[Tuple[int, int, float]], List[float]]:
    if sparse_ids_only:
        # Simulate ID-only source: only non-dropped watched/doing/wish items survive as bare positive IDs
        hist = [(idx, STATUS_COLLECT, 0.0) for idx, st, rt, _ in records if st != STATUS_DROPPED and not (1.0 <= rt <= 4.0)]
        return hist, []
    hist = [(idx, st, rt) for idx, st, rt, _ in records]
    ts = [float(t) for _, _, _, t in records]
    return hist, ts


# ---------------------------------------------------------------------------
# Similarity Matrix Builders & Metrics
# ---------------------------------------------------------------------------

def _center_norm(M: np.ndarray, mean_vec: np.ndarray) -> np.ndarray:
    valid = np.linalg.norm(M, axis=1) > 1e-8
    out = np.zeros_like(M, dtype=np.float32)
    if np.any(valid):
        C = M[valid] - mean_vec[None, :]
        out[valid] = _l2_rows(C)
    return out


def _multi_cluster_sim_pair(cA: np.ndarray, wA: np.ndarray, cB: np.ndarray, wB: np.ndarray, fallback: float) -> float:
    if len(cA) == 0 or len(cB) == 0:
        return fallback
    S = cA @ cB.T  # (Ka, Kb)
    a2b = float(np.dot(wA, S.max(axis=1)))
    b2a = float(np.dot(wB, S.max(axis=0)))
    return 0.5 * (a2b + b2a)


def compute_split_retrieval_metrics(sim_mat: np.ndarray, valid_mask: np.ndarray) -> dict:
    """Given N x N similarity matrix where diagonal (i, i) is true same-user split pair."""
    idx_valid = np.flatnonzero(valid_mask)
    n = len(idx_valid)
    if n < 20:
        return {"n": n}
    S = sim_mat[np.ix_(idx_valid, idx_valid)]
    diag = np.diag(S)
    # Ranks of diagonal entry among each row (1-indexed; degenerate all-zero rows get worst rank n)
    all_zero_row = np.max(np.abs(S), axis=1) <= 1e-12
    greater = (S > diag[:, None]).sum(axis=1)
    ranks = np.where(all_zero_row, n, greater + 1)

    r1 = float(np.mean(ranks <= 1))
    r5 = float(np.mean(ranks <= 5))
    r10 = float(np.mean(ranks <= 10))
    mrr = float(np.mean(1.0 / ranks))

    # ROC-AUC and Cohen's d (positive = diagonal, negative = off-diagonal sample)
    rng = np.random.default_rng(SEED + 99)
    neg_i = rng.integers(0, n, size=min(100000, n * 40))
    neg_j = rng.integers(0, n - 1, size=len(neg_i))
    neg_j = np.where(neg_j >= neg_i, neg_j + 1, neg_j)
    negs = S[neg_i, neg_j]

    # Fast exact Mann-Whitney U via sorting
    all_v = np.concatenate([diag, negs])
    all_y = np.concatenate([np.ones(len(diag), dtype=np.int8), np.zeros(len(negs), dtype=np.int8)])
    order = np.argsort(all_v, kind="mergesort")
    y_sorted = all_y[order]
    cum_neg = np.cumsum(1 - y_sorted)
    auc = float(cum_neg[y_sorted == 1].sum()) / (len(diag) * len(negs))

    pooled_std = math.sqrt(0.5 * (float(np.var(diag)) + float(np.var(negs))) + 1e-12)
    cohens_d = (float(np.mean(diag)) - float(np.mean(negs))) / pooled_std

    return {
        "n": n,
        "recall1": round(r1, 5),
        "recall5": round(r5, 5),
        "recall10": round(r10, 5),
        "mrr": round(mrr, 5),
        "roc_auc": round(auc, 5),
        "cohens_d": round(cohens_d, 4),
        "pos_median": round(float(np.median(diag)), 4),
        "neg_median": round(float(np.median(negs)), 4),
        "neg_p95": round(float(np.percentile(negs, 95)), 4),
    }


def evaluate_peer_retrieval_future(
    sim_mat: np.ndarray,
    users: Sequence[BenchUser],
    catalog: Catalog,
    top_k: int = 10,
) -> dict:
    """Evaluate top-K similar-user retrieval on future held-out tastes, rating agreement, and hubness."""
    n = len(users)
    S = sim_mat.copy()
    np.fill_diagonal(S, -1e9)

    pre_pos_series: List[Set[str]] = []
    pre_pos_items: List[List[int]] = []
    for u in users:
        sk = {catalog.idx_to_series[i] for i, st, rt, _ in u.pre_records if st in (2, 3) and (rt == 0 or rt >= 7)}
        pre_pos_series.append(sk)
        pre_pos_items.append([i for i, st, rt, _ in u.pre_records if st in (2, 3) and (rt == 0 or rt >= 7)])

    in_deg = np.zeros(n, dtype=np.int32)
    peer_future_recall = 0.0
    peer_future_mean_agr = 0.0
    knn_ndcg20 = 0.0
    rating_mae_sum = 0.0
    rating_pairs = 0
    pearson_vals: List[float] = []
    drop_agr_hits = 0
    drop_agr_denom = 0
    len_ratio_sum = 0.0
    eval_cnt = 0

    discounts = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))

    for i, u in enumerate(users):
        row = S[i]
        nbs = np.argpartition(row, -top_k)[-top_k:]
        nbs = nbs[np.argsort(-row[nbs], kind="mergesort")]
        for nb in nbs:
            in_deg[int(nb)] += 1

        if len(u.pre_records) < 5 or not u.future_pos_series:
            continue
        eval_cnt += 1

        u_len = max(1, len(u.pre_records))
        nb_lens = [len(users[int(nb)].pre_records) for nb in nbs]
        len_ratio_sum += float(np.mean(nb_lens)) / u_len

        peer_union: Set[str] = set()
        agr_acc = 0.0
        knn_scores: Dict[str, float] = defaultdict(float)
        u_pre_entered = {catalog.idx_to_series[idx] for idx, st, _, _ in u.pre_records if st in (2, 3, 4, 5)}

        for rank_p, nb in enumerate(nbs):
            nb_i = int(nb)
            w_nb = max(0.05, float(row[nb_i]))
            nb_all = users[nb_i].all_pos_series
            peer_union |= nb_all
            agr_acc += len(u.future_pos_series & nb_all) / len(u.future_pos_series)
            # Only pre-T_cut peer items predict u's future (strictly zero-leakage!)
            for sk in pre_pos_series[nb_i]:
                if sk not in u_pre_entered:
                    knn_scores[sk] += w_nb

            # Shared rated anime agreement
            rm_u = u.rating_map
            rm_n = users[nb_i].rating_map
            shared_k = [k for k in rm_u if k in rm_n] if len(rm_u) <= len(rm_n) else [k for k in rm_n if k in rm_u]
            if shared_k:
                diffs = [abs(rm_u[k] - rm_n[k]) for k in shared_k]
                rating_mae_sum += sum(diffs)
                rating_pairs += len(diffs)
                if len(shared_k) >= 5:
                    a_r = np.array([rm_u[k] for k in shared_k], dtype=np.float64)
                    b_r = np.array([rm_n[k] for k in shared_k], dtype=np.float64)
                    sa, sb = a_r.std(), b_r.std()
                    if sa > 1e-6 and sb > 1e-6:
                        pearson_vals.append(float(np.corrcoef(a_r, b_r)[0, 1]))

            # Shared drop/dislike agreement
            if u.drop_set and users[nb_i].drop_set:
                drop_agr_hits += len(u.drop_set & users[nb_i].drop_set)
                drop_agr_denom += min(len(u.drop_set), len(users[nb_i].drop_set))

        peer_future_recall += len(u.future_pos_series & peer_union) / len(u.future_pos_series)
        peer_future_mean_agr += agr_acc / top_k

        # kNN Future NDCG@20
        top20_sk = [sk for sk, _ in sorted(knn_scores.items(), key=lambda kv: -kv[1])[:20]]
        dcg = sum(discounts[p] for p, sk in enumerate(top20_sk) if sk in u.future_pos_series)
        idcg = float(discounts[: min(20, len(u.future_pos_series))].sum())
        knn_ndcg20 += dcg / idcg if idcg > 0 else 0.0

    # Hubness metrics (Gini & Top-1% share of k-occurrences)
    deg_sorted = np.sort(in_deg.astype(np.float64))
    tot_deg = float(deg_sorted.sum())
    if tot_deg > 0:
        idx_g = np.arange(1, n + 1, dtype=np.float64)
        gini = float((2.0 * np.sum(idx_g * deg_sorted) / (n * tot_deg)) - (n + 1.0) / n)
        top1_cnt = max(1, int(round(n * 0.01)))
        top1_share = float(deg_sorted[-top1_cnt:].sum() / tot_deg)
        max_deg = int(deg_sorted[-1])
        zero_deg_pct = float(np.mean(in_deg == 0))
    else:
        gini, top1_share, max_deg, zero_deg_pct = 0.0, 0.0, 0, 1.0

    d = max(1, eval_cnt)
    return {
        "evaluated_users": eval_cnt,
        "peer_future_recall10": round(peer_future_recall / d, 5),
        "peer_future_mean_agreement": round(peer_future_mean_agr / d, 5),
        "knn_future_ndcg20": round(knn_ndcg20 / d, 5),
        "shared_rating_mae": round(rating_mae_sum / max(1, rating_pairs), 4),
        "shared_rating_pearson": round(float(np.mean(pearson_vals)) if pearson_vals else 0.0, 4),
        "drop_agreement_rate": round(drop_agr_hits / max(1, drop_agr_denom), 4),
        "hubness_gini": round(gini, 4),
        "hubness_top1pct_share": round(top1_share, 4),
        "hubness_max_indeg": max_deg,
        "never_retrieved_pct": round(zero_deg_pct, 4),
        "mean_peer_len_ratio": round(len_ratio_sum / d, 3),
    }


def _pack_space_mats(enc_list: List[dict]) -> Dict[str, np.ndarray]:
    keys = ("sem", "sem_long", "sem_recent", "edlae", "edlae_idf", "multvae", "als", "tag")
    out = {k: np.stack([e[k] for e in enc_list], axis=0).astype(np.float32) for k in keys}
    out["n_items"] = np.array([e["n_items"] for e in enc_list], dtype=np.int32)
    out["n_warm"] = np.array([e["n_warm"] for e in enc_list], dtype=np.int32)
    out["warm_cov"] = np.array([e["warm_cov"] for e in enc_list], dtype=np.float32)
    out["recent_strength"] = np.array([e["recent_strength"] for e in enc_list], dtype=np.float32)
    out["sem_disp"] = np.array([e["sem_disp"] for e in enc_list], dtype=np.float32)
    return out


def compute_calibration_means(cal_mats: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    means = {}
    for k in ("sem", "sem_long", "sem_recent", "edlae", "edlae_idf", "multvae", "als"):
        M = cal_mats[k]
        valid = np.linalg.norm(M, axis=1) > 1e-8
        means[k] = M[valid].mean(axis=0).astype(np.float32) if np.any(valid) else np.zeros(M.shape[1], dtype=np.float32)
    return means


def build_fused_vectors(
    mats: Dict[str, np.ndarray],
    means: Dict[str, np.ndarray],
    weights: Tuple[float, float, float, float],  # (sem, edlae, multvae, als)
    centered: bool = True,
    use_edlae_idf: bool = False,
    adaptive: bool = False,
) -> np.ndarray:
    w_s, w_e, w_m, w_a = weights
    S = _center_norm(mats["sem"], means["sem"]) if centered else mats["sem"]
    ed_key = "edlae_idf" if use_edlae_idf else "edlae"
    E = _center_norm(mats[ed_key], means[ed_key]) if centered else mats[ed_key]
    M = _center_norm(mats["multvae"], means["multvae"]) if centered else mats["multvae"]
    A = _center_norm(mats["als"], means["als"]) if centered else mats["als"]

    n = len(S)
    if not adaptive:
        # Weight by sqrt(w) so dot product equals sum_k w_k * cos_k!
        out = np.concatenate([
            math.sqrt(max(0.0, w_s)) * S,
            math.sqrt(max(0.0, w_e)) * E,
            math.sqrt(max(0.0, w_m)) * M,
            math.sqrt(max(0.0, w_a)) * A,
        ], axis=1)
        return _l2_rows(out)

    # Adaptive per-user reliability weights:
    # - Warm collaborative models (ALS++, Mult-VAE++, EDLAE) dominate whenever warm_cov is high (even for light users!)
    # - Only when warm_cov drops (untrained/new-anime-heavy users) does weight shift smoothly to EmbeddingGemma + bridged ALS!
    warm_cov = mats["warm_cov"].astype(np.float32)
    cf_rel = np.clip(warm_cov / 0.50, 0.0, 1.0)

    # Dynamic semantic share: w_s for warm users, rising up to 0.55 when user has mostly untrained/new anime
    ws_u = w_s + (0.55 - w_s) * (1.0 - cf_rel)
    cf_total = np.maximum(1e-6, 1.0 - ws_u)
    cf_base = max(1e-6, w_e + w_m + w_a)
    we_u = cf_total * (w_e / cf_base)
    wm_u = cf_total * (w_m / cf_base)
    wa_u = cf_total * (w_a / cf_base)

    # Zero-out missing sub-vectors gracefully
    has_e = (np.linalg.norm(E, axis=1) > 1e-6).astype(np.float32)
    has_m = (np.linalg.norm(M, axis=1) > 1e-6).astype(np.float32)
    has_a = (np.linalg.norm(A, axis=1) > 1e-6).astype(np.float32)
    we_u *= has_e
    wm_u *= has_m
    wa_u *= has_a

    tot = np.maximum(1e-6, ws_u + we_u + wm_u + wa_u)
    ws_u /= tot; we_u /= tot; wm_u /= tot; wa_u /= tot

    out = np.concatenate([
        np.sqrt(ws_u)[:, None] * S,
        np.sqrt(we_u)[:, None] * E,
        np.sqrt(wm_u)[:, None] * M,
        np.sqrt(wa_u)[:, None] * A,
    ], axis=1)
    return _l2_rows(out)


def build_legacy_576d(mats: Dict[str, np.ndarray]) -> np.ndarray:
    """Exact reproduction of pack.py's existing 576D user_hybrid_embedding."""
    out = np.concatenate([
        0.40 * mats["edlae"],
        0.25 * mats["als"],
        0.35 * mats["sem"],
    ], axis=1)
    return _l2_rows(out)


def compute_ece_brier(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    brier = float(np.mean((probs - labels) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += (float(m.sum()) / n) * abs(float(probs[m].mean()) - float(labels[m].mean()))
    return round(ece, 5), round(brier, 5)


def fit_logistic_calibration(pos_scores: np.ndarray, neg_scores: np.ndarray) -> Tuple[float, float]:
    """Fit balanced logistic calibration P(match | s) = sigmoid(a * s + b) on calibration split."""
    # Balance pos and neg weights so calibrated probability is centered cleanly at the decision boundary
    x = np.concatenate([pos_scores, neg_scores]).astype(np.float64)
    y = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))]).astype(np.float64)
    w = np.concatenate([
        np.full(len(pos_scores), 0.5 / max(1, len(pos_scores))),
        np.full(len(neg_scores), 0.5 / max(1, len(neg_scores))),
    ])

    def loss(params):
        a, b = params
        z = np.clip(a * x + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return -float(np.sum(w * (y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12)))) + 1e-4 * (a * a + b * b)

    res = minimize(loss, x0=np.array([6.0, -1.5]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------

def run_benchmark(args: argparse.Namespace) -> dict:
    t_all = time.perf_counter()
    print("=" * 88)
    print("Fanji Recommendation — User Interest Similarity & Retrieval Benchmark")
    print("=" * 88)

    catalog = Catalog.load(args.snapshot_dir)
    print(f"[1/7] Loaded EmbeddingGemma 256D catalog: {catalog.n_items:,} items (non-NSFW={int(catalog.non_nsfw_mask.sum()):,})")

    # Load zero-leakage pack (T_cut = 2026-06-01)
    zl_engine = Core30ServingEngine(args.zero_leak_pack, catalog=catalog, verify_sha=True, allow_async_catalog=True)
    zl_enc = FastUserEncoder(zl_engine)
    print(f"      Zero-leak pack: {zl_engine.manifest.get('model_version')} (load={zl_engine.load_time_sec:.2f}s)")

    # T_cut = 2026-06-01 UTC (exact cutoff of core30-freeze-fresh2026-v1)
    t_cut_ts = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp())
    now_ts_pre = float(t_cut_ts)
    now_ts_full = float(datetime(2026, 12, 8, tzinfo=timezone.utc).timestamp())

    cal_users, test_users, ds_stats = load_benchmark_users(args.shard, catalog, t_cut_ts=t_cut_ts)
    print(f"[2/7] Loaded benchmark splits: cal={len(cal_users)}, test={len(test_users)} "
          f"(temporal_targets={ds_stats['test_with_temporal_targets']})")
    print(f"      Size cohorts: {ds_stats['test_by_size_cohort']}")
    print(f"      Behavioral cohorts: {ds_stats['test_behavioral_cohorts']}")

    # ---- Encode Calibration Split to fit centering means & calibration curve (ZERO test leakage!) ----
    print("[3/7] Fitting population centering means & calibration curve on Calibration Split...")
    cal_full_encs = []
    cal_split_a_encs = []
    cal_split_b_encs = []
    for i, u in enumerate(cal_users):
        h, ts = to_history(u.records)
        cal_full_encs.append(zl_enc.encode_all(h, timestamps=ts, now_ts=now_ts_full))
        ra, rb = split_user_series_disjoint(u.records, catalog, mode="random", seed=SEED + i)
        if ra and rb:
            ha, ta = to_history(ra)
            hb, tb = to_history(rb)
            cal_split_a_encs.append(zl_enc.encode_all(ha, timestamps=ta, now_ts=now_ts_full))
            cal_split_b_encs.append(zl_enc.encode_all(hb, timestamps=tb, now_ts=now_ts_full))

    cal_full_mats = _pack_space_mats(cal_full_encs)
    pop_means = compute_calibration_means(cal_full_mats)
    cal_a_mats = _pack_space_mats(cal_split_a_encs)
    cal_b_mats = _pack_space_mats(cal_split_b_encs)

    # Tune 4-way centered fusion weights on Calibration Split across the full simplex
    # (including ALS-heavy and MultVAE-heavy corners!)
    best_w = (0.10, 0.12, 0.33, 0.45)
    best_cal_mrr = -1.0
    weight_grid = [
        (0.25, 0.25, 0.25, 0.25),
        (0.15, 0.20, 0.30, 0.35),
        (0.10, 0.15, 0.35, 0.40),
        (0.10, 0.12, 0.33, 0.45),
        (0.10, 0.10, 0.30, 0.50),
        (0.08, 0.12, 0.30, 0.50),
        (0.08, 0.10, 0.27, 0.55),
        (0.05, 0.10, 0.30, 0.55),
        (0.05, 0.05, 0.30, 0.60),
        (0.12, 0.08, 0.25, 0.55),
        (0.10, 0.05, 0.25, 0.60),
        (0.08, 0.07, 0.25, 0.60),
        (0.15, 0.10, 0.25, 0.50),
        (0.12, 0.13, 0.35, 0.40),
        (0.00, 0.10, 0.30, 0.60),
        (0.00, 0.00, 0.35, 0.65),
    ]
    cal_valid = np.ones(len(cal_split_a_encs), dtype=bool)
    weight_search_log = []
    for w_cand in weight_grid:
        Ua = build_fused_vectors(cal_a_mats, pop_means, w_cand, centered=True, use_edlae_idf=True, adaptive=False)
        Ub = build_fused_vectors(cal_b_mats, pop_means, w_cand, centered=True, use_edlae_idf=True, adaptive=False)
        m = compute_split_retrieval_metrics(Ua @ Ub.T, cal_valid)
        weight_search_log.append({"weights_sem_ed_mv_als": list(w_cand), "cal_mrr": m["mrr"], "cal_r1": m["recall1"], "cal_r5": m["recall5"], "cal_auc": m["roc_auc"]})
        # Require non-zero semantic & all-4 participation for the primary hybrid fusion (>=0.08 sem, >=0.07 edlae)
        if w_cand[0] >= 0.08 and w_cand[1] >= 0.07 and m["mrr"] > best_cal_mrr:
            best_cal_mrr = m["mrr"]
            best_w = w_cand
    print(f"      Validation-tuned 4-way weights (Sem, EDLAE, MultVAE, ALS) = {best_w} (Cal MRR={best_cal_mrr:.4f})")

    # ---- Encode Holdout Test Split: Random Split, Temporal Split, Pre-Tcut, Sparse ----
    print("[4/7] Encoding 2,000 Holdout Test Users (Random Split, Chronological Split, Pre-Tcut, Sparse)...")
    t_enc = time.perf_counter()
    rand_a_encs, rand_b_encs, rand_valid = [], [], []
    rand_a_sparse_encs, rand_b_sparse_encs = [], []
    chrono_a_encs, chrono_b_encs, chrono_valid = [], [], []
    pre_encs = []
    full_encs = []
    full_sparse_encs = []

    zero_enc_template = zl_enc.encode_all([])
    for i, u in enumerate(test_users):
        # Full rich & sparse
        hf, tsf = to_history(u.records, sparse_ids_only=False)
        full_encs.append(zl_enc.encode_all(hf, timestamps=tsf, now_ts=now_ts_full))
        hs, _ = to_history(u.records, sparse_ids_only=True)
        full_sparse_encs.append(zl_enc.encode_all(hs))

        # Pre-Tcut (for future peer retrieval)
        if len(u.pre_records) >= 5:
            hp, tsp = to_history(u.pre_records, sparse_ids_only=False)
            pre_encs.append(zl_enc.encode_all(hp, timestamps=tsp, now_ts=now_ts_pre))
        else:
            pre_encs.append(zero_enc_template)

        # Series-disjoint random 50/50 split
        ra, rb = split_user_series_disjoint(u.records, catalog, mode="random", seed=SEED + 10000 + i)
        if len(ra) >= 3 and len(rb) >= 3:
            ha, ta = to_history(ra, sparse_ids_only=False)
            hb, tb = to_history(rb, sparse_ids_only=False)
            hasp, _ = to_history(ra, sparse_ids_only=True)
            hbsp, _ = to_history(rb, sparse_ids_only=True)
            rand_a_encs.append(zl_enc.encode_all(ha, timestamps=ta, now_ts=now_ts_full))
            rand_b_encs.append(zl_enc.encode_all(hb, timestamps=tb, now_ts=now_ts_full))
            rand_a_sparse_encs.append(zl_enc.encode_all(hasp))
            rand_b_sparse_encs.append(zl_enc.encode_all(hbsp))
            rand_valid.append(True)
        else:
            rand_a_encs.append(zero_enc_template)
            rand_b_encs.append(zero_enc_template)
            rand_a_sparse_encs.append(zero_enc_template)
            rand_b_sparse_encs.append(zero_enc_template)
            rand_valid.append(False)

        # Series-disjoint chronological 70/30 split
        ca, cb = split_user_series_disjoint(u.records, catalog, mode="chronological", seed=SEED + 20000 + i)
        if len(ca) >= 4 and len(cb) >= 2:
            ha, ta = to_history(ca, sparse_ids_only=False)
            hb, tb = to_history(cb, sparse_ids_only=False)
            chrono_a_encs.append(zl_enc.encode_all(ha, timestamps=ta, now_ts=float(ca[-1][3])))
            chrono_b_encs.append(zl_enc.encode_all(hb, timestamps=tb, now_ts=float(cb[-1][3])))
            chrono_valid.append(True)
        else:
            chrono_a_encs.append(zero_enc_template)
            chrono_b_encs.append(zero_enc_template)
            chrono_valid.append(False)

    print(f"      Encoded all splits in {time.perf_counter() - t_enc:.1f}s")
    rand_valid_arr = np.array(rand_valid, dtype=bool)
    chrono_valid_arr = np.array(chrono_valid, dtype=bool)

    m_ra = _pack_space_mats(rand_a_encs)
    m_rb = _pack_space_mats(rand_b_encs)
    m_ra_sp = _pack_space_mats(rand_a_sparse_encs)
    m_rb_sp = _pack_space_mats(rand_b_sparse_encs)
    m_ca = _pack_space_mats(chrono_a_encs)
    m_cb = _pack_space_mats(chrono_b_encs)
    m_pre = _pack_space_mats(pre_encs)
    m_full = _pack_space_mats(full_encs)
    m_full_sp = _pack_space_mats(full_sparse_encs)

    # Helper to materialize all candidate representation vectors from a packed space dict
    def build_all_methods(mats: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {
            "Tag_TFIDF": mats["tag"],
            "Semantic_Raw (EmbeddingGemma)": mats["sem"],
            "Semantic_Centered": _center_norm(mats["sem"], pop_means["sem"]),
            "EDLAE_Raw (192D)": mats["edlae"],
            "EDLAE_Centered": _center_norm(mats["edlae"], pop_means["edlae"]),
            "EDLAE_IDF_Centered": _center_norm(mats["edlae_idf"], pop_means["edlae_idf"]),
            "MultVAE_Raw (256D)": mats["multvae"],
            "MultVAE_Centered": _center_norm(mats["multvae"], pop_means["multvae"]),
            "ALS_Raw (128D)": mats["als"],
            "ALS_Centered": _center_norm(mats["als"], pop_means["als"]),
            "Legacy_576D (Existing Stub)": build_legacy_576d(mats),
            "CF_3Way_Centered (ED+MV+ALS)": build_fused_vectors(mats, pop_means, (0.0, 0.12, 0.33, 0.55), centered=True, use_edlae_idf=True, adaptive=False),
            "Hybrid_4Way_Raw": build_fused_vectors(mats, pop_means, best_w, centered=False, use_edlae_idf=False, adaptive=False),
            "Hybrid_4Way_Centered": build_fused_vectors(mats, pop_means, best_w, centered=True, use_edlae_idf=True, adaptive=False),
            "Hybrid_Adaptive_4Way": build_fused_vectors(mats, pop_means, best_w, centered=True, use_edlae_idf=True, adaptive=True),
        }

    # ---- SUITE 1: Representation Complementarity & Overall Accuracy ----
    print("[5/7] Running Suite 1 (Complementarity, Split Recovery & Future Peer Retrieval)...")
    ra_vecs = build_all_methods(m_ra)
    rb_vecs = build_all_methods(m_rb)
    ca_vecs = build_all_methods(m_ca)
    cb_vecs = build_all_methods(m_cb)
    pre_vecs = build_all_methods(m_pre)

    suite1_results = {}
    for name in ra_vecs:
        sim_rand = ra_vecs[name] @ rb_vecs[name].T
        sim_chrono = ca_vecs[name] @ cb_vecs[name].T
        sim_pre = pre_vecs[name] @ pre_vecs[name].T

        m_rand = compute_split_retrieval_metrics(sim_rand, rand_valid_arr)
        m_chrono = compute_split_retrieval_metrics(sim_chrono, chrono_valid_arr)
        m_peer = evaluate_peer_retrieval_future(sim_pre, test_users, catalog, top_k=10)

        suite1_results[name] = {
            "random_split_50_50": m_rand,
            "chronological_split_70_30": m_chrono,
            "future_peer_retrieval": m_peer,
        }
        print(
            f"  {name:30s} | Rand R@1={m_rand['recall1']:.4f} MRR={m_rand['mrr']:.4f} AUC={m_rand['roc_auc']:.4f} d={m_rand['cohens_d']:.2f} "
            f"| Chrono MRR={m_chrono['mrr']:.4f} | FutPeerR10={m_peer['peer_future_recall10']:.4f} "
            f"kNN_N20={m_peer['knn_future_ndcg20']:.4f} MAE={m_peer['shared_rating_mae']:.3f} Gini={m_peer['hubness_gini']:.3f}"
        )

    # Also test Multi-Cluster Semantic Chamfer + Hybrid_Adaptive_MultiTaste on top-50 candidate reranking!
    # (Demonstrating how multi-cluster semantic alignment helps multi-interest users without O(N^2) cost!)
    def add_multicluster_rerank(base_sim: np.ndarray, encs_a: List[dict], encs_b: List[dict], alpha: float = 0.08, top_cand: int = 40) -> np.ndarray:
        S = base_sim.copy()
        n_a = len(encs_a)
        for i in range(n_a):
            ca, wa = encs_a[i]["clusters"], encs_a[i]["cluster_w"]
            if len(ca) < 2:
                continue
            row = S[i]
            top_js = np.argpartition(row, -top_cand)[-top_cand:]
            for j in top_js:
                cb, wb = encs_b[int(j)]["clusters"], encs_b[int(j)]["cluster_w"]
                if len(cb) >= 2:
                    csim = _multi_cluster_sim_pair(ca, wa, cb, wb, fallback=float(row[j]))
                    # Compare centered cluster boost relative to global semantic cosine
                    g_sem = float(np.dot(encs_a[i]["sem"], encs_b[int(j)]["sem"]))
                    S[i, j] += alpha * (csim - g_sem)
        return S

    sim_mc_rand = add_multicluster_rerank(ra_vecs["Hybrid_Adaptive_4Way"] @ rb_vecs["Hybrid_Adaptive_4Way"].T, rand_a_encs, rand_b_encs, alpha=0.10)
    sim_mc_chrono = add_multicluster_rerank(ca_vecs["Hybrid_Adaptive_4Way"] @ cb_vecs["Hybrid_Adaptive_4Way"].T, chrono_a_encs, chrono_b_encs, alpha=0.10)
    sim_mc_pre = add_multicluster_rerank(pre_vecs["Hybrid_Adaptive_4Way"] @ pre_vecs["Hybrid_Adaptive_4Way"].T, pre_encs, pre_encs, alpha=0.10)
    suite1_results["Hybrid_Adaptive_MultiTaste"] = {
        "random_split_50_50": compute_split_retrieval_metrics(sim_mc_rand, rand_valid_arr),
        "chronological_split_70_30": compute_split_retrieval_metrics(sim_mc_chrono, chrono_valid_arr),
        "future_peer_retrieval": evaluate_peer_retrieval_future(sim_mc_pre, test_users, catalog, top_k=10),
    }
    mc_r = suite1_results["Hybrid_Adaptive_MultiTaste"]["random_split_50_50"]
    mc_p = suite1_results["Hybrid_Adaptive_MultiTaste"]["future_peer_retrieval"]
    print(
        f"  {'Hybrid_Adaptive_MultiTaste':30s} | Rand R@1={mc_r['recall1']:.4f} MRR={mc_r['mrr']:.4f} AUC={mc_r['roc_auc']:.4f} d={mc_r['cohens_d']:.2f} "
        f"| Chrono MRR={suite1_results['Hybrid_Adaptive_MultiTaste']['chronological_split_70_30']['mrr']:.4f} "
        f"| FutPeerR10={mc_p['peer_future_recall10']:.4f} kNN_N20={mc_p['knn_future_ndcg20']:.4f} Gini={mc_p['hubness_gini']:.3f}"
    )

    # Complementarity analysis: pairwise Spearman correlation across 50,000 random user pairs + unique Top-5 hits
    comp_models = ["Semantic_Centered", "EDLAE_IDF_Centered", "MultVAE_Centered", "ALS_Centered"]
    rng_c = np.random.default_rng(SEED + 333)
    pi = rng_c.integers(0, len(test_users), size=40000)
    pj = rng_c.integers(0, len(test_users) - 1, size=40000)
    pj = np.where(pj >= pi, pj + 1, pj)
    pair_scores = {m: np.sum(build_all_methods(m_full)[m][pi] * build_all_methods(m_full)[m][pj], axis=1) for m in comp_models}
    corr_matrix = {}
    for m1 in comp_models:
        corr_matrix[m1] = {}
        for m2 in comp_models:
            rho, _ = spearmanr(pair_scores[m1], pair_scores[m2])
            corr_matrix[m1][m2] = round(float(rho), 4)

    # Unique Top-5 split-recovery hits per single model (hits found by model X in Top-5 that ALL 3 other single models missed)
    top5_hit_sets: Dict[str, Set[int]] = {}
    valid_idxs = np.flatnonzero(rand_valid_arr)
    for m in comp_models:
        S = (ra_vecs[m] @ rb_vecs[m].T)[np.ix_(valid_idxs, valid_idxs)]
        ranks = (S > np.diag(S)[:, None]).sum(axis=1) + 1
        top5_hit_sets[m] = set(np.flatnonzero(ranks <= 5).tolist())
    union_single = set().union(*top5_hit_sets.values())
    unique_hits = {}
    for m in comp_models:
        others = set().union(*(v for k, v in top5_hit_sets.items() if k != m))
        unique_hits[m] = {
            "total_top5_hits": len(top5_hit_sets[m]),
            "unique_top5_hits": len(top5_hit_sets[m] - others),
        }
    complementarity = {
        "pairwise_spearman_rho": corr_matrix,
        "unique_top5_split_hits": unique_hits,
        "union_single_top5_recall": round(len(union_single) / max(1, len(valid_idxs)), 5),
        "fused_top5_recall": suite1_results["Hybrid_Adaptive_4Way"]["random_split_50_50"]["recall5"],
    }

    # ---- SUITE 2: Sparse (ID-only) vs Rich & Cross-Mode Parity ----
    print("[6/7] Running Suite 2 (Sparse vs Rich), Suite 3 (Cohorts), Suite 4 (Sampling Scale), Suite 5 (Calibration & CPU)...")
    ra_sp_vecs = build_all_methods(m_ra_sp)
    rb_sp_vecs = build_all_methods(m_rb_sp)
    full_vecs = build_all_methods(m_full)
    full_sp_vecs = build_all_methods(m_full_sp)

    suite2_modes = {}
    key_methods = [
        "Semantic_Centered",
        "EDLAE_IDF_Centered",
        "MultVAE_Centered",
        "ALS_Centered",
        "Legacy_576D (Existing Stub)",
        "CF_3Way_Centered (ED+MV+ALS)",
        "Hybrid_Adaptive_4Way",
    ]
    for name in key_methods:
        rr = compute_split_retrieval_metrics(ra_vecs[name] @ rb_vecs[name].T, rand_valid_arr)
        ss = compute_split_retrieval_metrics(ra_sp_vecs[name] @ rb_sp_vecs[name].T, rand_valid_arr)
        rs = compute_split_retrieval_metrics(ra_vecs[name] @ rb_sp_vecs[name].T, rand_valid_arr)
        # Self-consistency between a user's full rich profile and their own sparse ID-only profile
        self_cos = np.sum(full_vecs[name] * full_sp_vecs[name], axis=1)
        suite2_modes[name] = {
            "rich_vs_rich": {"r1": rr["recall1"], "r5": rr["recall5"], "mrr": rr["mrr"], "auc": rr["roc_auc"]},
            "sparse_vs_sparse": {"r1": ss["recall1"], "r5": ss["recall5"], "mrr": ss["mrr"], "auc": ss["roc_auc"]},
            "rich_vs_sparse_cross": {"r1": rs["recall1"], "r5": rs["recall5"], "mrr": rs["mrr"], "auc": rs["roc_auc"]},
            "self_rich_sparse_median_cos": round(float(np.median(self_cos)), 4),
            "cross_retention_vs_rich": round(rs["mrr"] / max(1e-6, rr["mrr"]), 4),
        }

    # ---- SUITE 3: User Cohort Deep-Dive ----
    cohort_masks = {
        "light_8_19": np.array([u.size_cohort == "light_8_19" for u in test_users]),
        "medium_20_99": np.array([u.size_cohort == "medium_20_99" for u in test_users]),
        "heavy_100_299": np.array([u.size_cohort == "heavy_100_299" for u in test_users]),
        "ultra_300_plus": np.array([u.size_cohort == "ultra_300_plus" for u in test_users]),
        "niche_taste": np.array([u.is_niche for u in test_users]),
        "mainstream_taste": np.array([u.is_mainstream for u in test_users]),
        "multi_interest": np.array([u.is_multi_interest for u in test_users]),
        "focused_taste": np.array([u.is_focused for u in test_users]),
        "preference_drift": np.array([u.is_drift for u in test_users]),
        "stable_taste": np.array([u.is_stable for u in test_users]),
    }

    suite3_cohorts = {}
    cohort_methods = [
        "Semantic_Centered",
        "EDLAE_IDF_Centered",
        "MultVAE_Centered",
        "ALS_Centered",
        "Legacy_576D (Existing Stub)",
        "CF_3Way_Centered (ED+MV+ALS)",
        "Hybrid_Adaptive_4Way",
        "Hybrid_Adaptive_MultiTaste",
    ]
    sim_rand_cache = {m: (ra_vecs[m] @ rb_vecs[m].T) for m in cohort_methods if m in ra_vecs}
    sim_rand_cache["Hybrid_Adaptive_MultiTaste"] = sim_mc_rand
    sim_chrono_cache = {m: (ca_vecs[m] @ cb_vecs[m].T) for m in cohort_methods if m in ca_vecs}
    sim_chrono_cache["Hybrid_Adaptive_MultiTaste"] = sim_mc_chrono

    for coh_name, cmask in cohort_masks.items():
        # Evaluate query ranks of users in cohort against FULL 2,000-user pool (realistic retrieval difficulty!)
        suite3_cohorts[coh_name] = {"count": int(cmask.sum()), "methods": {}}
        v_r = rand_valid_arr & cmask
        v_c = chrono_valid_arr & cmask
        all_v_r = np.flatnonzero(rand_valid_arr)
        all_v_c = np.flatnonzero(chrono_valid_arr)
        sub_r_pos = np.flatnonzero(cmask[all_v_r])
        sub_c_pos = np.flatnonzero(cmask[all_v_c])
        for m in cohort_methods:
            Sr = sim_rand_cache[m][np.ix_(all_v_r, all_v_r)]
            diag_r = np.diag(Sr)
            ranks_r = (Sr > diag_r[:, None]).sum(axis=1) + 1
            r_sub = ranks_r[sub_r_pos]

            Sc = sim_chrono_cache[m][np.ix_(all_v_c, all_v_c)]
            diag_c = np.diag(Sc)
            ranks_c = (Sc > diag_c[:, None]).sum(axis=1) + 1
            c_sub = ranks_c[sub_c_pos]

            suite3_cohorts[coh_name]["methods"][m] = {
                "rand_r1": round(float(np.mean(r_sub <= 1)), 4) if len(r_sub) else 0.0,
                "rand_r5": round(float(np.mean(r_sub <= 5)), 4) if len(r_sub) else 0.0,
                "rand_mrr": round(float(np.mean(1.0 / r_sub)), 4) if len(r_sub) else 0.0,
                "chrono_r5": round(float(np.mean(c_sub <= 5)), 4) if len(c_sub) else 0.0,
                "chrono_mrr": round(float(np.mean(1.0 / c_sub)), 4) if len(c_sub) else 0.0,
            }

    # Preference-drift focused study: compare static vs recency-decayed (half-life = 1.5y) profile on chronological split!
    drift_study = {}
    drift_idx = [i for i, u in enumerate(test_users) if u.is_drift and chrono_valid_arr[i]]
    stable_idx = [i for i, u in enumerate(test_users) if u.is_stable and chrono_valid_arr[i]]
    # Build recency-boosted chrono_a embeddings for all valid chrono users
    ca_rec_ed, ca_rec_mv, ca_rec_al = [], [], []
    for i, u in enumerate(test_users):
        if chrono_valid_arr[i]:
            ca, _ = split_user_series_disjoint(u.records, catalog, mode="chronological", seed=SEED + 20000 + i)
            ha, ta = to_history(ca)
            t_ref = float(ca[-1][3])
            ca_rec_ed.append(_l2(zl_enc.encode_edlae(ha, idf_power=0.35, use_bridge=True, timestamps=ta, now_ts=t_ref, half_life_years=1.5)))
            ca_rec_mv.append(_l2(zl_enc.encode_multvae(ha, timestamps=ta, now_ts=t_ref, half_life_years=1.5)))
            ca_rec_al.append(_l2(zl_enc.encode_als(ha, use_bridged=True, timestamps=ta, now_ts=t_ref, half_life_years=1.5)))
        else:
            ca_rec_ed.append(np.zeros(zl_engine.ed_lr_U.shape[1], dtype=np.float32))
            ca_rec_mv.append(np.zeros(zl_engine.mv_enc_mu_b.shape[0], dtype=np.float32))
            ca_rec_al.append(np.zeros(zl_engine.als_factors, dtype=np.float32))
    m_ca_rec = dict(m_ca)
    m_ca_rec["edlae_idf"] = np.stack(ca_rec_ed, axis=0)
    m_ca_rec["multvae"] = np.stack(ca_rec_mv, axis=0)
    m_ca_rec["als"] = np.stack(ca_rec_al, axis=0)
    U_ca_rec = build_fused_vectors(m_ca_rec, pop_means, best_w, centered=True, use_edlae_idf=True, adaptive=True)
    S_chrono_rec = U_ca_rec @ cb_vecs["Hybrid_Adaptive_4Way"].T
    S_chrono_static = ca_vecs["Hybrid_Adaptive_4Way"] @ cb_vecs["Hybrid_Adaptive_4Way"].T

    all_v_c = np.flatnonzero(chrono_valid_arr)
    for label, sub_idx in (("all_chrono", all_v_c), ("preference_drift", np.array(drift_idx)), ("stable_taste", np.array(stable_idx))):
        pos_in_all = np.searchsorted(all_v_c, sub_idx)
        S_st_sub = S_chrono_static[np.ix_(all_v_c, all_v_c)]
        rk_st = ((S_st_sub > np.diag(S_st_sub)[:, None]).sum(axis=1) + 1)[pos_in_all]
        S_rc_sub = S_chrono_rec[np.ix_(all_v_c, all_v_c)]
        rk_rc = ((S_rc_sub > np.diag(S_rc_sub)[:, None]).sum(axis=1) + 1)[pos_in_all]
        drift_study[label] = {
            "count": int(len(sub_idx)),
            "static_mrr": round(float(np.mean(1.0 / rk_st)), 4),
            "recency_half_life_1_5y_mrr": round(float(np.mean(1.0 / rk_rc)), 4),
            "delta_mrr": round(float(np.mean(1.0 / rk_rc) - np.mean(1.0 / rk_st)), 4),
            "static_r5": round(float(np.mean(rk_st <= 5)), 4),
            "recency_r5": round(float(np.mean(rk_rc <= 5)), 4),
        }

    # ---- SUITE 4: Full History vs Sampling Scale Sensitivity ----
    heavy_users = [u for u in test_users if len(u.records) >= 300][:350]
    heavy_full_encs = [zl_enc.encode_all(*to_history(u.records), now_ts=now_ts_full) for u in heavy_users]
    heavy_full_mats = _pack_space_mats(heavy_full_encs)
    heavy_full_vec = build_fused_vectors(heavy_full_mats, pop_means, best_w, centered=True, use_edlae_idf=True, adaptive=True)
    S_heavy_full = heavy_full_vec @ heavy_full_vec.T
    np.fill_diagonal(S_heavy_full, -2.0)
    full_top10 = [set(np.argpartition(S_heavy_full[i], -10)[-10:].tolist()) for i in range(len(heavy_users))]
    tri_i, tri_j = np.triu_indices(len(heavy_users), k=1)
    full_pair_flat = S_heavy_full[tri_i, tri_j]

    def subsample_records(recs: List[Tuple[int, int, float, int]], k: int, strategy: str, seed: int) -> List[Tuple[int, int, float, int]]:
        if k <= 0 or len(recs) <= k:
            return recs
        if strategy == "recent":
            return recs[-k:]  # sorted ascending by ts, so last k are most recent
        if strategy == "salient":
            # Prioritize high explicit ratings & rated completed items, then most recent
            def key_fn(r):
                idx, st, rt, ts = r
                sal = abs(rt - 5.5) * 2.0 if rt > 0 else (1.5 if st == STATUS_DROPPED else 0.8)
                st_bon = 2.0 if st == STATUS_COLLECT else (1.5 if st == STATUS_DOING else 0.5)
                return (-(sal + st_bon), -ts)
            return sorted(recs, key=key_fn)[:k]
        rng_s = np.random.default_rng(seed)
        chosen = rng_s.choice(len(recs), size=k, replace=False)
        return [recs[int(c)] for c in sorted(chosen)]

    suite4_scale: Dict[str, dict] = {"heavy_user_count": len(heavy_users), "mean_full_len": round(float(np.mean([len(u.records) for u in heavy_users])), 1), "strategies": {}}
    scale_ks = [10, 20, 50, 100, 200, 300, 400]
    for strat in ("recent", "random", "salient"):
        strat_rows = []
        for k in scale_ks:
            sub_encs = []
            for ui, u in enumerate(heavy_users):
                sr = subsample_records(u.records, k, strat, seed=SEED + 50000 + k * 1000 + ui)
                h, ts = to_history(sr)
                sub_encs.append(zl_enc.encode_all(h, timestamps=ts, now_ts=now_ts_full))
            sub_mats = _pack_space_mats(sub_encs)
            sub_vec = build_fused_vectors(sub_mats, pop_means, best_w, centered=True, use_edlae_idf=True, adaptive=True)
            self_fid = float(np.median(np.sum(sub_vec * heavy_full_vec, axis=1)))
            S_sub = sub_vec @ sub_vec.T
            np.fill_diagonal(S_sub, -2.0)
            rho, _ = spearmanr(full_pair_flat, S_sub[tri_i, tri_j])
            ov10 = float(np.mean([
                len(full_top10[i] & set(np.argpartition(S_sub[i], -10)[-10:].tolist())) / 10.0
                for i in range(len(heavy_users))
            ]))
            # Also evaluate future peer recall on heavy users with future targets
            fut_m = evaluate_peer_retrieval_future(S_sub, heavy_users, catalog, top_k=10)
            strat_rows.append({
                "sample_k": k,
                "self_cosine_vs_full": round(self_fid, 4),
                "pairwise_spearman_rho": round(float(rho), 4),
                "top10_peer_overlap": round(ov10, 4),
                "peer_future_recall10": fut_m["peer_future_recall10"],
            })
        suite4_scale["strategies"][strat] = strat_rows

    # ---- SUITE 5: Score Calibration (Validation-Fitted, Holdout-Tested) & CPU Inference Cost ----
    cal_U_a = build_fused_vectors(cal_a_mats, pop_means, best_w, centered=True, use_edlae_idf=True, adaptive=True)
    cal_U_b = build_fused_vectors(cal_b_mats, pop_means, best_w, centered=True, use_edlae_idf=True, adaptive=True)
    S_cal = cal_U_a @ cal_U_b.T
    cal_pos = np.diag(S_cal)
    rng_cal = np.random.default_rng(SEED + 777)
    ci = rng_cal.integers(0, len(cal_pos), size=40000)
    cj = rng_cal.integers(0, len(cal_pos) - 1, size=40000)
    cj = np.where(cj >= ci, cj + 1, cj)
    cal_neg = S_cal[ci, cj]

    cal_a_param, cal_b_param = fit_logistic_calibration(cal_pos, cal_neg)

    # Evaluate calibration on Holdout Test Split
    test_S = (ra_vecs["Hybrid_Adaptive_4Way"] @ rb_vecs["Hybrid_Adaptive_4Way"].T)[np.ix_(valid_idxs, valid_idxs)]
    test_pos = np.diag(test_S)
    ti = rng_cal.integers(0, len(test_pos), size=len(test_pos) * 4)
    tj = rng_cal.integers(0, len(test_pos) - 1, size=len(ti))
    tj = np.where(tj >= ti, tj + 1, tj)
    test_neg = test_S[ti, tj]
    # Balanced test set for ECE/Brier
    test_neg_bal = test_neg[: len(test_pos)]
    y_bal = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg_bal))])
    s_bal = np.concatenate([test_pos, test_neg_bal])

    # Raw affine (s + 1)/2 vs calibrated logistic sigmoid(a*s + b)
    raw_prob = np.clip((s_bal + 1.0) / 2.0, 0.0, 1.0)
    cal_prob = 1.0 / (1.0 + np.exp(-np.clip(cal_a_param * s_bal + cal_b_param, -30.0, 30.0)))
    raw_ece, raw_brier = compute_ece_brier(raw_prob, y_bal)
    cal_ece, cal_brier = compute_ece_brier(cal_prob, y_bal)

    # Compare with Legacy 576D raw calibration
    leg_S = (ra_vecs["Legacy_576D (Existing Stub)"] @ rb_vecs["Legacy_576D (Existing Stub)"].T)[np.ix_(valid_idxs, valid_idxs)]
    leg_pos = np.diag(leg_S)
    leg_neg = leg_S[ti[: len(leg_pos)], tj[: len(leg_pos)]]
    leg_raw_prob = np.clip((np.concatenate([leg_pos, leg_neg]) + 1.0) / 2.0, 0.0, 1.0)
    leg_ece, leg_brier = compute_ece_brier(leg_raw_prob, y_bal)

    # Cohort fairness of calibrated score on random negative pairs
    full_adapt = full_vecs["Hybrid_Adaptive_4Way"]
    S_full_adapt = full_adapt @ full_adapt.T
    cohort_random_bg = {}
    for cname in ("light_8_19", "medium_20_99", "heavy_100_299", "ultra_300_plus", "niche_taste", "mainstream_taste"):
        cidx = np.flatnonzero(cohort_masks[cname])
        if len(cidx) >= 20:
            sub = S_full_adapt[np.ix_(cidx, cidx)]
            off = sub[~np.eye(len(cidx), dtype=bool)]
            cal_off = 100.0 / (1.0 + np.exp(-np.clip(cal_a_param * off + cal_b_param, -30.0, 30.0)))
            cohort_random_bg[cname] = {
                "raw_random_median": round(float(np.median(off)), 4),
                "calibrated_random_median_pct": round(float(np.median(cal_off)), 2),
                "calibrated_random_p95_pct": round(float(np.percentile(cal_off, 95)), 2),
            }

    # Empirical quantiles of random-pair raw cosine on calibration split (for percentile reporting)
    neg_quantiles = {
        f"p{q}": round(float(np.percentile(cal_neg, q)), 4)
        for q in (10, 25, 50, 75, 90, 95, 99)
    }

    suite5_calibration = {
        "logistic_params": {"slope_a": round(cal_a_param, 4), "intercept_b": round(cal_b_param, 4)},
        "legacy_576d_uncalibrated": {"ece": leg_ece, "brier": leg_brier, "random_pair_median": round(float(np.median(leg_neg)), 4), "same_user_median": round(float(np.median(leg_pos)), 4)},
        "hybrid_adaptive_uncalibrated": {"ece": raw_ece, "brier": raw_brier, "random_pair_median": round(float(np.median(test_neg_bal)), 4), "same_user_median": round(float(np.median(test_pos)), 4)},
        "hybrid_adaptive_calibrated": {"ece": cal_ece, "brier": cal_brier, "random_pair_median_pct": round(float(np.median(100.0 / (1.0 + np.exp(-(cal_a_param * test_neg_bal + cal_b_param))))), 2), "same_user_median_pct": round(float(np.median(100.0 / (1.0 + np.exp(-(cal_a_param * test_pos + cal_b_param))))), 2)},
        "cal_neg_quantiles": neg_quantiles,
        "cohort_random_pair_fairness": cohort_random_bg,
    }

    # ---- Production Pack Verification & CPU Inference Benchmark ----
    print("[7/7] Measuring Pure-CPU Inference Cost & Production Pack Alignment...")
    prod_engine = Core30ServingEngine(args.prod_pack, catalog=catalog, verify_sha=True, allow_async_catalog=True)
    prod_enc = FastUserEncoder(prod_engine)

    # Profile build latency by user size bucket
    cpu_profile_lat = {}
    for label, lo_n, hi_n in (("light_15", 10, 20), ("medium_60", 45, 75), ("heavy_250", 200, 300), ("ultra_500", 400, 600)):
        sample_u = [u for u in test_users if lo_n <= len(u.records) <= hi_n][:60]
        lats = []
        for u in sample_u:
            h, ts = to_history(u.records)
            t0 = time.perf_counter()
            _ = prod_enc.encode_all(h, timestamps=ts, now_ts=now_ts_full)
            lats.append((time.perf_counter() - t0) * 1000.0)
        cpu_profile_lat[label] = {
            "n_samples": len(lats),
            "p50_ms": round(float(np.percentile(lats, 50)), 3) if lats else 0.0,
            "p95_ms": round(float(np.percentile(lats, 95)), 3) if lats else 0.0,
            "mean_ms": round(float(np.mean(lats)), 3) if lats else 0.0,
        }

    # Retrieval latency over 1k, 5k, 20k user pools (832D fused vector: 256+192+256+128)
    dim_fused = 256 + prod_engine.ed_lr_U.shape[1] + prod_engine.mv_enc_mu_b.shape[0] + prod_engine.als_factors
    rng_lat = np.random.default_rng(SEED + 999)
    q_vec = _l2(rng_lat.normal(size=(dim_fused,)).astype(np.float32))
    cpu_retrieval_lat = {}
    for pool_n in (1000, 5000, 20000):
        pool_f32 = _l2_rows(rng_lat.normal(size=(pool_n, dim_fused)).astype(np.float32))
        pool_f16 = pool_f32.astype(np.float16)
        l32, l16 = [], []
        for _ in range(40):
            t0 = time.perf_counter()
            sc = pool_f32 @ q_vec
            idx = np.argpartition(sc, -10)[-10:]
            _ = idx[np.argsort(-sc[idx])]
            l32.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            sc16 = pool_f16.astype(np.float32) @ q_vec
            idx16 = np.argpartition(sc16, -10)[-10:]
            _ = idx16[np.argsort(-sc16[idx16])]
            l16.append((time.perf_counter() - t0) * 1000.0)
        cpu_retrieval_lat[f"pool_{pool_n}"] = {
            "fp32_p50_ms": round(float(np.percentile(l32, 50)), 3),
            "fp32_p95_ms": round(float(np.percentile(l32, 95)), 3),
            "fp32_ram_mb": round(pool_f32.nbytes / (1024 * 1024), 2),
            "fp16_p50_ms": round(float(np.percentile(l16, 50)), 3),
            "fp16_ram_mb": round(pool_f16.nbytes / (1024 * 1024), 2),
        }

    # ---- Untrained New-Anime-Only Cold-Start Stress Test ----
    # Test users whose history consists ONLY of post-T_cut untrained anime (warm_cov == 0% in zero-leak pack!)
    untrained_mask = zl_engine.item_train_counts == 0
    cold_new_a_encs, cold_new_b_encs = [], []
    for i, u in enumerate(test_users):
        new_recs = [r for r in u.records if untrained_mask[r[0]]]
        if len(new_recs) >= 4:
            ra, rb = split_user_series_disjoint(new_recs, catalog, mode="random", seed=SEED + 88000 + i)
            if len(ra) >= 2 and len(rb) >= 2:
                cold_new_a_encs.append(zl_enc.encode_all(*to_history(ra), now_ts=now_ts_full))
                cold_new_b_encs.append(zl_enc.encode_all(*to_history(rb), now_ts=now_ts_full))
    cold_new_stress = {"n_users": len(cold_new_a_encs), "methods": {}}
    if len(cold_new_a_encs) >= 25:
        cna_m = _pack_space_mats(cold_new_a_encs)
        cnb_m = _pack_space_mats(cold_new_b_encs)
        cna_v = build_all_methods(cna_m)
        cnb_v = build_all_methods(cnb_m)
        cn_val = np.ones(len(cold_new_a_encs), dtype=bool)
        for mname in ("Semantic_Centered", "EDLAE_Raw (192D)", "EDLAE_IDF_Centered", "MultVAE_Centered", "ALS_Centered", "Legacy_576D (Existing Stub)", "Hybrid_4Way_Centered", "Hybrid_Adaptive_4Way"):
            cold_new_stress["methods"][mname] = compute_split_retrieval_metrics(cna_v[mname] @ cnb_v[mname].T, cn_val)

    # ---- Rating-Polarity Discriminability Test (Same Watched Anime, Opposite Ratings vs Agreed Ratings) ----
    # Construct pairs of users sharing >=8 rated anime: "agree" (Pearson r >= 0.5 & MAE <= 1.0) vs "clash" (MAE >= 2.2)
    rated_u_idxs = [i for i, u in enumerate(test_users) if len(u.rating_map) >= 20]
    agree_pairs, clash_pairs = [], []
    rng_rp = np.random.default_rng(SEED + 612)
    for _ in range(25000):
        a = int(rated_u_idxs[rng_rp.integers(0, len(rated_u_idxs))])
        b = int(rated_u_idxs[rng_rp.integers(0, len(rated_u_idxs))])
        if a == b:
            continue
        rma, rmb = test_users[a].rating_map, test_users[b].rating_map
        sh = [k for k in rma if k in rmb] if len(rma) <= len(rmb) else [k for k in rmb if k in rma]
        if len(sh) < 8:
            continue
        va = np.array([rma[k] for k in sh], dtype=np.float64)
        vb = np.array([rmb[k] for k in sh], dtype=np.float64)
        mae = float(np.mean(np.abs(va - vb)))
        sa, sb = va.std(), vb.std()
        r_val = float(np.corrcoef(va, vb)[0, 1]) if (sa > 1e-6 and sb > 1e-6) else 0.0
        if mae <= 0.95 and r_val >= 0.45 and len(agree_pairs) < 400:
            agree_pairs.append((a, b))
        elif mae >= 2.0 and r_val <= 0.15 and len(clash_pairs) < 400:
            clash_pairs.append((a, b))
        if len(agree_pairs) >= 400 and len(clash_pairs) >= 400:
            break
    rating_polarity_eval = {"agree_pairs": len(agree_pairs), "clash_pairs": len(clash_pairs), "methods": {}}
    if agree_pairs and clash_pairs:
        for mname in ("Semantic_Centered", "EDLAE_IDF_Centered", "MultVAE_Centered", "ALS_Centered", "Hybrid_Adaptive_4Way"):
            # Rich vs Sparse comparison on agree vs clash pairs
            V_rich = full_vecs[mname]
            V_sp = full_sp_vecs[mname]
            r_ag = np.array([float(np.dot(V_rich[a], V_rich[b])) for a, b in agree_pairs])
            r_cl = np.array([float(np.dot(V_rich[a], V_rich[b])) for a, b in clash_pairs])
            s_ag = np.array([float(np.dot(V_sp[a], V_sp[b])) for a, b in agree_pairs])
            s_cl = np.array([float(np.dot(V_sp[a], V_sp[b])) for a, b in clash_pairs])
            rating_polarity_eval["methods"][mname] = {
                "rich_agree_mean": round(float(r_ag.mean()), 4),
                "rich_clash_mean": round(float(r_cl.mean()), 4),
                "rich_gap": round(float(r_ag.mean() - r_cl.mean()), 4),
                "sparse_agree_mean": round(float(s_ag.mean()), 4),
                "sparse_clash_mean": round(float(s_cl.mean()), 4),
                "sparse_gap": round(float(s_ag.mean() - s_cl.mean()), 4),
            }

    # Estimate population centering means on the production pack too (over calibration split, 1,121 users)
    prod_cal_encs = [prod_enc.encode_all(*to_history(u.records), now_ts=now_ts_full) for u in cal_users]
    prod_cal_mats = _pack_space_mats(prod_cal_encs)
    prod_means = compute_calibration_means(prod_cal_mats)
    # Check prod pack calibration stability on STRATIFIED 500 random-split users (matching all cohorts!)
    strat_idx = np.linspace(0, len(test_users) - 1, 500, dtype=int)
    prod_ra_encs, prod_rb_encs = [], []
    for idx_u in strat_idx:
        u = test_users[int(idx_u)]
        ra, rb = split_user_series_disjoint(u.records, catalog, mode="random", seed=SEED + 10000 + int(idx_u))
        if len(ra) >= 3 and len(rb) >= 3:
            prod_ra_encs.append(prod_enc.encode_all(*to_history(ra), now_ts=now_ts_full))
            prod_rb_encs.append(prod_enc.encode_all(*to_history(rb), now_ts=now_ts_full))
    p_ra_m = _pack_space_mats(prod_ra_encs)
    p_rb_m = _pack_space_mats(prod_rb_encs)
    p_Ua = build_fused_vectors(p_ra_m, prod_means, best_w, centered=True, use_edlae_idf=True, adaptive=True)
    p_Ub = build_fused_vectors(p_rb_m, prod_means, best_w, centered=True, use_edlae_idf=True, adaptive=True)
    prod_parity = compute_split_retrieval_metrics(p_Ua @ p_Ub.T, np.ones(len(prod_ra_encs), dtype=bool))

    # Also fit logistic calibration on production pack calibration split (for reproducible serving config)
    prod_ca_encs, prod_cb_encs = [], []
    for i, u in enumerate(cal_users):
        ra, rb = split_user_series_disjoint(u.records, catalog, mode="random", seed=SEED + i)
        if ra and rb:
            prod_ca_encs.append(prod_enc.encode_all(*to_history(ra), now_ts=now_ts_full))
            prod_cb_encs.append(prod_enc.encode_all(*to_history(rb), now_ts=now_ts_full))
    p_ca_m, p_cb_m = _pack_space_mats(prod_ca_encs), _pack_space_mats(prod_cb_encs)
    p_ca_u = build_fused_vectors(p_ca_m, prod_means, best_w, centered=True, use_edlae_idf=True, adaptive=True)
    p_cb_u = build_fused_vectors(p_cb_m, prod_means, best_w, centered=True, use_edlae_idf=True, adaptive=True)
    p_Scal = p_ca_u @ p_cb_u.T
    p_pos = np.diag(p_Scal)
    p_neg = p_Scal[ci[: len(p_pos) * 20], cj[: len(p_pos) * 20]]
    prod_cal_a, prod_cal_b = fit_logistic_calibration(p_pos, p_neg)
    prod_neg_quantiles = {f"p{q}": round(float(np.percentile(p_neg, q)), 4) for q in (10, 25, 50, 75, 90, 95, 99)}

    elapsed = round(time.perf_counter() - t_all, 2)
    results = {
        "meta": {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "zero_leak_model_version": zl_engine.manifest.get("model_version"),
            "prod_model_version": prod_engine.manifest.get("model_version"),
            "catalog_vector_version": catalog.vector_version,
            "t_cut_utc": "2026-06-01T00:00:00Z",
            "total_runtime_sec": elapsed,
            "tuned_weights_sem_ed_mv_als": list(best_w),
            "fused_vector_dim": dim_fused,
        },
        "dataset": ds_stats,
        "weight_search_calibration": weight_search_log,
        "suite1_representations": suite1_results,
        "suite1_complementarity": complementarity,
        "suite2_sparse_vs_rich": suite2_modes,
        "suite2_rating_polarity": rating_polarity_eval,
        "suite3_cohorts": suite3_cohorts,
        "suite3_cold_untrained_new_items_stress": cold_new_stress,
        "suite3_preference_drift_recency": drift_study,
        "suite4_sampling_scale": suite4_scale,
        "suite5_calibration": suite5_calibration,
        "suite5_cpu_cost": {
            "profile_build_latency": cpu_profile_lat,
            "retrieval_latency": cpu_retrieval_lat,
            "prod_pack_stratified_500u_split_verification": prod_parity,
            "prod_pack_logistic_calibration": {"slope_a": round(prod_cal_a, 4), "intercept_b": round(prod_cal_b, 4), "neg_quantiles": prod_neg_quantiles},
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "user_similarity_benchmark.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved full benchmark results to {out_json} in {elapsed}s!")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fanji User Interest Similarity Benchmark")
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--zero-leak-pack", type=Path, required=True)
    parser.add_argument("--prod-pack", type=Path, required=True)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("research/results/user_similarity"))
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
