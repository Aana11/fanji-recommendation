"""Faithful pure-NumPy implementation of Fanji Recommendation Core 2.3 (Content Semantic + Multi-Cluster + MMR)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import scipy.sparse as sp

from .catalog import Catalog
from .constants import STATUS_COLLECT, STATUS_DOING, STATUS_DROPPED, STATUS_ON_HOLD, STATUS_WISH
from .scoring import normalize_timestamp_sec


def collection_weight(status: int, rating: float) -> float:
    if not math.isfinite(rating) or rating < 0 or rating > 10:
        return 0.0
    if status == STATUS_DROPPED:
        return -1.0
    if status == STATUS_ON_HOLD:
        return -0.25
    if status == STATUS_WISH:
        base = 0.3
    elif status == STATUS_DOING:
        base = 0.7
    elif status == STATUS_COLLECT:
        base = 1.0
    else:
        return 0.0
    if rating <= 0:
        return base * 0.5
    return base * max(-1.0, min(1.0, (rating - 6.0) / 4.0))


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12 or not math.isfinite(n):
        return np.zeros_like(v, dtype=np.float32)
    return (v / n).astype(np.float32)


@dataclass
class Core23Profile:
    user_vector: np.ndarray  # (256,)
    long_term: np.ndarray
    short_term: np.ndarray
    recent_strength: float
    cold_start: bool
    cluster_vectors: np.ndarray  # (K, 256)
    cluster_weights: np.ndarray  # (K,)
    tag_affinity: Dict[str, float]
    creator_affinity: Dict[str, float]
    source_ids: Set[int]
    community_quality: float = 0.0
    community_popularity: float = 0.0


class Core23Engine:
    """Vectorized Core 2.3 scorer & recommender over a Catalog."""

    W_SEMANTIC = 0.45
    W_TAG = 0.15
    W_CREATOR = 0.10
    W_QUALITY = 0.10
    W_RECENT = 0.10
    W_RELATION = 0.05
    W_EXPLORATION = 0.05
    GLOBAL_SEMANTIC = 0.40
    CLUSTER_SEMANTIC = 0.60
    MMR_LAMBDA = 0.75
    CLUSTER_MAX_SHARE = 0.45
    CLUSTER_QUOTA_PENALTY = 0.12
    STUDIO_RUN_PENALTY = 0.10
    IP_PENALTY = 0.10
    TAG_REDUNDANCY = 0.05
    RANK_POOL = 50

    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.tag_to_items: Dict[str, np.ndarray] = {}
        self.creator_to_items: Dict[str, np.ndarray] = {}
        tmp_t: Dict[str, List[int]] = {}
        tmp_c: Dict[str, List[int]] = {}
        self.tag_lens = np.maximum(1, np.array([len(s.tags) for s in catalog.subjects], dtype=np.float32))
        self.creator_lens = np.maximum(1, np.array([len(s.creators) for s in catalog.subjects], dtype=np.float32))
        for i, s in enumerate(catalog.subjects):
            for t in s.tags:
                tmp_t.setdefault(t, []).append(i)
            for c in s.creators:
                tmp_c.setdefault(c, []).append(i)
        for t, arr in tmp_t.items():
            self.tag_to_items[t] = np.unique(np.array(arr, dtype=np.int32))
        for c, arr in tmp_c.items():
            self.creator_to_items[c] = np.unique(np.array(arr, dtype=np.int32))

        # Precompute sparse CSR incidence matrices for vectorized tag/creator scoring (~2.3 MB)
        self._tag_vocab: Dict[str, int] = {}
        t_rows: List[np.ndarray] = []
        t_cols: List[np.ndarray] = []
        for t, arr in self.tag_to_items.items():
            if len(arr) > 0:
                ti = len(self._tag_vocab)
                self._tag_vocab[t] = ti
                t_rows.append(np.full(len(arr), ti, dtype=np.int32))
                t_cols.append(arr)
        if t_rows:
            rr = np.concatenate(t_rows)
            cc = np.concatenate(t_cols)
            self._tag_mat = sp.csr_matrix(
                (np.ones(len(rr), dtype=np.float32), (rr, cc)),
                shape=(len(self._tag_vocab), catalog.n_items),
                dtype=np.float32,
            )
        else:
            self._tag_mat = sp.csr_matrix((0, catalog.n_items), dtype=np.float32)

        self._creator_vocab: Dict[str, int] = {}
        c_rows: List[np.ndarray] = []
        c_cols: List[np.ndarray] = []
        for c, arr in self.creator_to_items.items():
            if len(arr) > 0:
                ci = len(self._creator_vocab)
                self._creator_vocab[c] = ci
                c_rows.append(np.full(len(arr), ci, dtype=np.int32))
                c_cols.append(arr)
        if c_rows:
            rr = np.concatenate(c_rows)
            cc = np.concatenate(c_cols)
            self._creator_mat = sp.csr_matrix(
                (np.ones(len(rr), dtype=np.float32), (rr, cc)),
                shape=(len(self._creator_vocab), catalog.n_items),
                dtype=np.float32,
            )
        else:
            self._creator_mat = sp.csr_matrix((0, catalog.n_items), dtype=np.float32)

        self.related_map: List[np.ndarray] = []
        for s in catalog.subjects:
            rel_idx = [catalog.id_to_idx[rid] for rid in s.related_ids if rid in catalog.id_to_idx]
            self.related_map.append(np.array(rel_idx, dtype=np.int32) if rel_idx else np.empty(0, dtype=np.int32))

    def build_profile(
        self,
        history: List[Tuple[int, int, float]],
        timestamps: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
    ) -> Core23Profile:
        cat = self.catalog
        vecs = cat.vectors

        totals: Dict[str, float] = {}
        peaks: Dict[str, float] = {}
        item_keys: Dict[int, str] = {}
        raw_weights: Dict[int, float] = {}
        for idx, status, rating in history:
            if idx < 0 or idx >= cat.n_items or idx in item_keys:
                continue
            w = collection_weight(status, rating)
            raw_weights[idx] = w
            sk = cat.idx_to_series[idx] + (":neg" if w < 0 else ":pos")
            item_keys[idx] = sk
            aw = abs(w)
            totals[sk] = totals.get(sk, 0.0) + aw
            peaks[sk] = max(peaks.get(sk, 0.0), aw)

        scales = {
            idx: min(1.0, 1.5 * peaks[sk] / max(1e-6, totals[sk]))
            for idx, sk in item_keys.items()
        }

        long_vec = np.zeros(256, dtype=np.float64)
        short_vec = np.zeros(256, dtype=np.float64)
        total_mass = 0.0
        recent_mass = 0.0
        tag_aff: Dict[str, float] = {}
        creator_aff: Dict[str, float] = {}
        pos_sources: List[Tuple[float, int]] = []
        series_groups: Dict[str, List[Tuple[int, float]]] = {}

        norm_now = normalize_timestamp_sec(now_ts) if now_ts is not None else 0.0
        for pos, (idx, status, rating) in enumerate(history):
            if idx not in raw_weights:
                continue
            base_w = raw_weights[idx]
            w = base_w * scales[idx]
            total_mass += abs(w)
            long_vec += w * vecs[idx]

            if timestamps is not None and norm_now > 0.0 and pos < len(timestamps):
                ts_sec = normalize_timestamp_sec(timestamps[pos])
                if ts_sec > 0.0:
                    days = (norm_now - ts_sec) / 86400.0
                    if 0.0 <= days <= 90.0:
                        decay = 0.5 ** (days / 30.0)
                        recent_mass += abs(w) * decay
                        short_vec += (w * decay) * vecs[idx]

            s = cat.subjects[idx]
            for t in s.tags:
                tag_aff[t] = tag_aff.get(t, 0.0) + w
            for c in s.creators:
                creator_aff[c] = creator_aff.get(c, 0.0) + w
            if w > 0:
                pos_sources.append((w, idx))
            if base_w > 0:
                series_groups.setdefault(cat.idx_to_series[idx], []).append((idx, base_w))

        long_norm = _l2_normalize(long_vec)
        short_norm = _l2_normalize(short_vec)
        recent_strength = min(1.0, recent_mass / total_mass) if total_mass > 0 else 0.0
        user_vec = _l2_normalize(0.7 * long_norm + (0.3 * recent_strength) * short_norm)
        cold_start = float(np.linalg.norm(user_vec)) < 0.5

        pos_sources.sort(key=lambda x: (-x[0], x[1]))
        source_ids = {idx for _, idx in pos_sources[:128]}

        cluster_vecs = np.zeros((0, 256), dtype=np.float32)
        cluster_weights = np.zeros((0,), dtype=np.float32)

        if not cold_start and len(series_groups) >= 3:
            pts_vec, pts_w, pts_id = [], [], []
            for members in series_groups.values():
                gv = np.zeros(256, dtype=np.float64)
                mw = 0.0
                min_id = 10**9
                for idx, bw in members:
                    gv += bw * vecs[idx]
                    mw = max(mw, bw)
                    min_id = min(min_id, cat.subjects[idx].subject_id)
                gn = _l2_normalize(gv)
                if np.linalg.norm(gn) > 0.5:
                    pts_vec.append(gn)
                    pts_w.append(mw)
                    pts_id.append(min_id)

            if len(pts_vec) >= 3:
                order = sorted(range(len(pts_vec)), key=lambda i: (-pts_w[i], pts_id[i]))[:512]
                P = np.stack([pts_vec[i] for i in order], axis=0)
                W = np.array([pts_w[i] for i in order], dtype=np.float32)
                M = len(order)
                k = min(6, M // 3, max(3, int(round(math.sqrt(M / 3.0)))))
                if k >= 1:
                    centers = [P[0].copy()]
                    while len(centers) < k:
                        C_mat = np.stack(centers, axis=0)
                        dist = 1.0 - (P @ C_mat.T).max(axis=1)
                        best_i = int(np.argmax(dist))
                        if float(dist[best_i]) <= 0.02:
                            break
                        centers.append(P[best_i].copy())
                    C_mat = np.stack(centers, axis=0)
                    for _ in range(8):
                        assign = np.argmax(P @ C_mat.T, axis=1)
                        for g in range(len(C_mat)):
                            mask = assign == g
                            if np.any(mask):
                                s_v = (P[mask] * W[mask, None]).sum(axis=0)
                                n = float(np.linalg.norm(s_v))
                                if n > 1e-12:
                                    C_mat[g] = s_v / n
                    assign = np.argmax(P @ C_mat.T, axis=1)
                    kept_c, kept_w = [], []
                    for g in range(len(C_mat)):
                        mask = assign == g
                        if int(mask.sum()) >= 3:
                            kept_c.append(C_mat[g])
                            kept_w.append(float(W[mask].sum()))
                    if kept_c:
                        cluster_vecs = np.stack(kept_c, axis=0).astype(np.float32)
                        cw = np.array(kept_w, dtype=np.float32)
                        cluster_weights = cw / cw.sum()

        comm_q, comm_p = self._community_preference(history)
        return Core23Profile(
            user_vector=user_vec,
            long_term=long_norm,
            short_term=short_norm,
            recent_strength=recent_strength,
            cold_start=cold_start,
            cluster_vectors=cluster_vecs,
            cluster_weights=cluster_weights,
            tag_affinity=tag_aff,
            creator_affinity=creator_aff,
            source_ids=source_ids,
            community_quality=comm_q,
            community_popularity=comm_p,
        )

    def _community_preference(self, history: List[Tuple[int, int, float]]) -> Tuple[float, float]:
        cat = self.catalog
        seen_s = set()
        qs, ps, rs = [], [], []
        for idx, status, rating in history:
            if idx < 0 or idx >= cat.n_items or status == STATUS_WISH or rating < 1 or rating > 10:
                continue
            s = cat.subjects[idx]
            if s.rating_total <= 0:
                continue
            sk = cat.idx_to_series[idx]
            if sk in seen_s:
                continue
            seen_s.add(sk)
            qs.append(s.bayes_quality)
            ps.append(math.log1p(s.rating_total))
            rs.append(float(rating))
            if len(qs) >= 1000:
                break
        n = len(qs)
        if n < 20:
            return 0.0, 0.0
        q_arr = np.array(qs, dtype=np.float64)
        p_arr = np.array(ps, dtype=np.float64)
        r_arr = np.array(rs, dtype=np.float64)
        q_pct = (np.argsort(np.argsort(q_arr)) + 0.5) / n * 2.0 - 1.0
        p_pct = (np.argsort(np.argsort(p_arr)) + 0.5) / n * 2.0 - 1.0
        r_c = r_arr - r_arr.mean()

        def corr(a: np.ndarray, b: np.ndarray) -> float:
            va = float(np.dot(a - a.mean(), a - a.mean()))
            vb = float(np.dot(b - b.mean(), b - b.mean()))
            if va * vb <= 1e-6:
                return 0.0
            return max(-1.0, min(1.0, float(np.dot(a - a.mean(), b - b.mean())) / math.sqrt(va * vb)))

        def partial(t: float, ctrl: float, ov: float) -> float:
            if abs(ov) >= 0.95 or abs(ctrl) >= 0.999:
                return 0.0
            val = (t - ctrl * ov) / math.sqrt((1.0 - ctrl * ctrl) * (1.0 - ov * ov))
            return 0.0 if abs(val) < 0.15 else max(-1.0, min(1.0, val))

        qy = corr(q_pct, r_c)
        py = corr(p_pct, r_c)
        qp = corr(q_pct, p_pct)
        conf = n / (n + 20.0)
        return 0.02 * conf * partial(qy, py, qp), 0.015 * conf * partial(py, qy, qp)

    def score_all(self, profile: Core23Profile, seed: int = 42, include_exploration: bool = True) -> np.ndarray:
        cat = self.catalog
        N = cat.n_items
        vecs = cat.vectors

        if profile.cold_start:
            semantic = np.zeros(N, dtype=np.float32)
        else:
            global_sim = vecs @ profile.user_vector
            if len(profile.cluster_vectors) > 0:
                cluster_sem = (vecs @ profile.cluster_vectors.T) @ profile.cluster_weights
                semantic = self.GLOBAL_SEMANTIC * global_sim + self.CLUSTER_SEMANTIC * cluster_sem
            else:
                semantic = global_sim

        if float(np.linalg.norm(profile.short_term)) > 0.5:
            recent = (vecs @ profile.short_term) * profile.recent_strength
        else:
            recent = np.zeros(N, dtype=np.float32)

        t_idx: List[int] = []
        t_w: List[float] = []
        for t, w in profile.tag_affinity.items():
            if w != 0.0:
                ti = self._tag_vocab.get(t)
                if ti is not None:
                    t_idx.append(ti)
                    t_w.append(w)
        if t_idx:
            tag_sum = np.asarray(np.asarray(t_w, dtype=np.float32) @ self._tag_mat[t_idx], dtype=np.float32).ravel()
        else:
            tag_sum = np.zeros(N, dtype=np.float32)
        tag_score = np.clip(tag_sum / self.tag_lens, -1.0, 1.0)

        c_idx: List[int] = []
        c_w: List[float] = []
        for c, w in profile.creator_affinity.items():
            if w != 0.0:
                ci = self._creator_vocab.get(c)
                if ci is not None:
                    c_idx.append(ci)
                    c_w.append(w)
        if c_idx:
            creator_sum = np.asarray(np.asarray(c_w, dtype=np.float32) @ self._creator_mat[c_idx], dtype=np.float32).ravel()
        else:
            creator_sum = np.zeros(N, dtype=np.float32)
        creator_score = np.clip(creator_sum / self.creator_lens, -1.0, 1.0)

        quality = cat.bayes_qualities

        relation = np.zeros(N, dtype=np.float32)
        for src_idx in profile.source_ids:
            rel_idxs = self.related_map[src_idx]
            if len(rel_idxs) > 0:
                relation[rel_idxs] = 1.0

        if include_exploration:
            h = ((cat.idx_to_id.astype(np.uint64) ^ np.uint64(seed)) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
            exploration = (h.astype(np.float64) / 4294967295.0).astype(np.float32)
        else:
            exploration = np.zeros(N, dtype=np.float32)

        total = (
            self.W_SEMANTIC * semantic
            + self.W_TAG * tag_score
            + self.W_CREATOR * creator_score
            + self.W_QUALITY * quality
            + self.W_RECENT * recent
            + self.W_RELATION * relation
            + self.W_EXPLORATION * exploration
        )
        if profile.community_quality != 0.0 or profile.community_popularity != 0.0:
            q_norm = np.clip((quality - 0.65) / 0.25, -1.0, 1.0)
            p_norm = np.clip((cat.log_pop - 5.0) / 4.0, -1.0, 1.0)
            total = total + profile.community_quality * q_norm + profile.community_popularity * p_norm
        return total.astype(np.float32)

    def recommend(
        self,
        history: List[Tuple[int, int, float]],
        top_k: int = 20,
        seed: int = 42,
        use_mmr: bool = True,
        allowed_item_mask: Optional[np.ndarray] = None,
        timestamps: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
        precomputed_scores: Optional[np.ndarray] = None,
        profile: Optional[Core23Profile] = None,
    ) -> List[Tuple[int, float]]:
        if profile is None:
            profile = self.build_profile(history, timestamps=timestamps, now_ts=now_ts)
        scores = precomputed_scores if precomputed_scores is not None else self.score_all(profile, seed=seed)
        pool_size = self.RANK_POOL if use_mmr else top_k
        collapsed = self.catalog.collapse_and_filter_scores(
            scores, history, top_k=pool_size, exclude_wish=True, allowed_item_mask=allowed_item_mask
        )
        if not use_mmr or len(collapsed) <= 1:
            return collapsed[:top_k]
        return self.mmr_diversify(collapsed, profile, top_k=top_k)

    def mmr_diversify(
        self,
        candidates: List[Tuple[int, float]],
        profile: Core23Profile,
        top_k: int = 20,
        mmr_lambda: float = 0.75,
    ) -> List[Tuple[int, float]]:
        cat = self.catalog
        vecs = cat.vectors
        remaining = list(candidates)
        chosen: List[Tuple[int, float]] = []

        has_clusters = len(profile.cluster_vectors) > 0
        cand_cluster: Dict[int, int] = {}
        if has_clusters:
            c_idxs = [idx for idx, _ in remaining]
            sims = vecs[c_idxs] @ profile.cluster_vectors.T
            best_c = np.argmax(sims, axis=1)
            for idx, cid in zip(c_idxs, best_c):
                cand_cluster[idx] = int(cid)

        cluster_counts: Dict[int, int] = {}
        redundancies: Dict[int, float] = {idx: 0.0 for idx, _ in remaining}
        cap = top_k if len(profile.cluster_vectors) <= 1 else int(math.ceil(top_k * self.CLUSTER_MAX_SHARE))

        while remaining and len(chosen) < top_k:
            last_studio = cat.studios[chosen[-1][0]] if chosen else ""
            prev_studio = cat.studios[chosen[-2][0]] if len(chosen) >= 2 else ""

            best_pos = -1
            best_val = -1e18
            for relaxed in (False, True):
                for pos, (idx, sc) in enumerate(remaining):
                    cid = cand_cluster.get(idx, -1)
                    used = cluster_counts.get(cid, 0)
                    if not relaxed and has_clusters and cid >= 0 and used >= cap:
                        continue
                    studio = cat.studios[idx]
                    if not relaxed and studio and studio == last_studio and studio == prev_studio:
                        continue
                    red = redundancies[idx]
                    quota = top_k if (not has_clusters or cid < 0) else max(1.0, (top_k - 2) * float(profile.cluster_weights[cid]))
                    val = (
                        mmr_lambda * sc
                        - (1.0 - mmr_lambda) * red
                        - (self.CLUSTER_QUOTA_PENALTY * used / quota if has_clusters and cid >= 0 else 0.0)
                        - (self.STUDIO_RUN_PENALTY if studio and studio == last_studio else 0.0)
                    )
                    if val > best_val:
                        best_val = val
                        best_pos = pos
                if best_pos >= 0:
                    break
            if best_pos < 0:
                break

            sel_idx, sel_sc = remaining.pop(best_pos)
            chosen.append((sel_idx, sel_sc))
            cid = cand_cluster.get(sel_idx, -1)
            if cid >= 0:
                cluster_counts[cid] = cluster_counts.get(cid, 0) + 1

            sel_vec = vecs[sel_idx]
            sel_sub = cat.subjects[sel_idx]
            sel_tags = cat.all_tag_sets[sel_idx]
            for idx, _ in remaining:
                sub = cat.subjects[idx]
                cost = float(np.dot(vecs[idx], sel_vec))
                if sub.ip_key and sub.ip_key == sel_sub.ip_key:
                    cost += self.IP_PENALTY
                if sub.tags:
                    ov = len(cat.all_tag_sets[idx] & sel_tags)
                    cost += self.TAG_REDUNDANCY * ov / len(sub.tags)
                if cost > redundancies[idx]:
                    redundancies[idx] = cost

        return chosen
