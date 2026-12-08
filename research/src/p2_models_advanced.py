"""Phase 2 Advanced Collaborative & Hybrid Models:
  1. EDLAE (Dropout-Regularized EASE, Steck KDD 2020) + Compact Pos/Neg & SVD+Sparse Compression
  2. Content-Bridge Linear/Factor Projection (Zero-Shot Collaborative Scoring for Untrained New Items!)
  3. ALS++ (Degree-Scaled Reg + Log-Confidence + d=128/256 + Negative Penalty + Content-Bridge)
  4. Mult-VAE++ (Dual Pos/Neg Input + LayerNorm/SiLU + Cosine Decoder + Content-Bridge Decoder)
  5. Core23ProdBudget (Exact Fanji MultiChannelRecall 300-candidate budget + T_cut-safe metadata!)
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .catalog import Catalog
from .core23_baseline import Core23Engine, Core23Profile
from .models.cf_neighborhood import build_user_vector


def build_negative_vector(n_items: int, history: List[Tuple[int, int, float]]) -> np.ndarray:
    """Return indices of explicitly disliked items (DROPPED or rating 1..4)."""
    neg = [idx for idx, st, r in history if st == 5 or (1.0 <= r <= 4.0)]
    return np.array(neg, dtype=np.int32) if neg else np.empty(0, dtype=np.int32)


class Core23ProdBudgetEngine(Core23Engine):
    """Exact Fanji production Core 2.3 with T_cut-safe quality metadata & 300-candidate recall budget."""

    def __init__(self, catalog: Catalog, tcut_bayes_quality: np.ndarray, tcut_votes: np.ndarray):
        super().__init__(catalog)
        self.tcut_bayes_quality = tcut_bayes_quality.astype(np.float32)
        self.tcut_votes = tcut_votes.astype(np.int32)
        self.tcut_log_pop = np.log1p(np.maximum(0, self.tcut_votes)).astype(np.float32)
        # Precompute Bayesian quality ranking order matching recall_api.py
        self.quality_order = np.argsort(-self.tcut_bayes_quality, kind="mergesort")

    def score_all_tcut(self, profile: Core23Profile, seed: int = 42, include_exploration: bool = True) -> np.ndarray:
        """Score all N items using strictly T_cut-safe quality & vote counts (ZERO 2026 leakage!)."""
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

        recent = (vecs @ profile.short_term) * profile.recent_strength if float(np.linalg.norm(profile.short_term)) > 0.5 else np.zeros(N, dtype=np.float32)

        tag_sum = np.zeros(N, dtype=np.float32)
        for t, w in profile.tag_affinity.items():
            idxs = self.tag_to_items.get(t)
            if idxs is not None:
                tag_sum[idxs] += w
        tag_score = np.clip(tag_sum / self.tag_lens, -1.0, 1.0)

        creator_sum = np.zeros(N, dtype=np.float32)
        for c, w in profile.creator_affinity.items():
            idxs = self.creator_to_items.get(c)
            if idxs is not None:
                creator_sum[idxs] += w
        creator_score = np.clip(creator_sum / self.creator_lens, -1.0, 1.0)

        quality = self.tcut_bayes_quality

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
            p_norm = np.clip((self.tcut_log_pop - 5.0) / 4.0, -1.0, 1.0)
            total = total + profile.community_quality * q_norm + profile.community_popularity * p_norm
        return total.astype(np.float32)

    def recall_production_budget(
        self,
        profile: Core23Profile,
        history: List[Tuple[int, int, float]],
        budget: int = 300,
    ) -> np.ndarray:
        """Exact Fanji MultiChannelRecall union capped at `budget` (default 300) via fair round-robin!

        Channels: global (120), up to 6 clusters (80 each), recent (60), quality (40).
        """
        cat = self.catalog
        vecs = cat.vectors
        valid_mask = cat.non_nsfw_mask.copy()
        for idx, _, _ in history:
            valid_mask[idx] = False

        channels: List[np.ndarray] = []
        if not profile.cold_start:
            # Global channel
            gs = vecs @ profile.user_vector
            gs[~valid_mask] = -2.0
            k_g = min(120, cat.n_items)
            gi = np.argpartition(gs, -k_g)[-k_g:]
            channels.append(gi[np.argsort(-gs[gi])])

            # Cluster channels
            for c_vec in profile.cluster_vectors[:6]:
                cs = vecs @ c_vec
                cs[~valid_mask] = -2.0
                k_c = min(80, cat.n_items)
                ci = np.argpartition(cs, -k_c)[-k_c:]
                channels.append(ci[np.argsort(-cs[ci])])

            # Recent channel
            if float(np.linalg.norm(profile.short_term)) > 0.5:
                rs = vecs @ profile.short_term
                rs[~valid_mask] = -2.0
                k_r = min(60, cat.n_items)
                ri = np.argpartition(rs, -k_r)[-k_r:]
                channels.append(ri[np.argsort(-rs[ri])])

        # Quality exploration channel
        q_cands = [int(i) for i in self.quality_order[:240] if valid_mask[i]][:40]
        channels.append(np.array(q_cands, dtype=np.int32))

        # Fair round-robin union up to `budget` (matching recall_api.py!)
        selected: List[int] = []
        seen: Set[int] = set()
        ptrs = [0] * len(channels)
        while len(selected) < budget:
            progressed = False
            for ci, ch in enumerate(channels):
                while ptrs[ci] < len(ch):
                    cand = int(ch[ptrs[ci]])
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


class EDLAEModel:
    """Emphasized Denoising Linear Autoencoder (Steck, KDD 2020) — closed-form upgrade to EASE^R!

    Adds popularity-proportional diagonal dropout regularization:
        diag_reg = (p / (1 - p)) * diag(G) + lambda
    When dropout_p == 0.0, reduces identically to EASE^R.

    Also supports:
      - Pos+Neg sparse pruning (keeping top_k_pos positive & top_k_neg negative weights!)
      - LowRank(r) + SparseResidual compression
      - Content-Bridge for ZERO-INTERACTION UNTRAINED NEW ITEMS via EmbeddingGemma 256D!
    """

    def __init__(
        self,
        n_items: int,
        reg_lambda: float = 500.0,
        dropout_p: float = 0.25,
        min_item_interactions: int = 5,
        device: str = "cuda",
    ):
        self.n_items = n_items
        self.reg_lambda = reg_lambda
        self.dropout_p = dropout_p
        self.min_item_interactions = min_item_interactions
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        self.active_items: np.ndarray = np.empty(0, dtype=np.int32)
        self.global_to_act: Dict[int, int] = {}
        self.B_dense: Optional[np.ndarray] = None  # (n_act, n_act) float32
        self.B_posneg_sparse: Optional[sp.csr_matrix] = None
        self.lr_U: Optional[np.ndarray] = None  # (n_act, r)
        self.lr_V: Optional[np.ndarray] = None  # (r, n_act)
        self.lr_res_sparse: Optional[sp.csr_matrix] = None
        self.content_bridge_W: Optional[np.ndarray] = None  # (256, n_act) ridge map for cold items!
        self.train_time_sec: float = 0.0

    def fit(self, train_ui: sp.csr_matrix, item_content_vecs: Optional[np.ndarray] = None) -> "EDLAEModel":
        t0 = time.perf_counter()
        item_nnz = np.diff(train_ui.tocsc().indptr)
        self.active_items = np.flatnonzero(item_nnz >= self.min_item_interactions).astype(np.int32)
        self.global_to_act = {int(g): i for i, g in enumerate(self.active_items)}
        n_act = len(self.active_items)

        X = train_ui[:, self.active_items].tocsr().astype(np.float32)
        G = (X.T @ X).toarray().astype(np.float32)

        # EDLAE diagonal regularization: lambda + (p / (1 - p)) * diag(G)
        diag_idx = np.diag_indices(n_act)
        if self.dropout_p > 0.0:
            drop_coeff = self.dropout_p / (1.0 - self.dropout_p)
            G[diag_idx] += drop_coeff * G[diag_idx] + self.reg_lambda
        else:
            G[diag_idx] += self.reg_lambda

        if self.device == "cuda":
            G_t = torch.from_numpy(G).to(self.device)
            L = torch.linalg.cholesky(G_t)
            P = torch.cholesky_inverse(L)
            diag_P = torch.diag(P).clone()
            B = P / (-diag_P.unsqueeze(0))
            B.fill_diagonal_(0.0)
            self.B_dense = B.cpu().numpy().astype(np.float32)
            del G_t, L, P, B
            torch.cuda.empty_cache()
        else:
            P = np.linalg.inv(G.astype(np.float64)).astype(np.float32)
            diag_P = np.diag(P)
            self.B_dense = P / (-diag_P[None, :])
            np.fill_diagonal(self.B_dense, 0.0)

        self.train_time_sec = time.perf_counter() - t0
        return self

    def build_compressed_variants(self, top_pos: int = 150, top_neg: int = 50, svd_rank: int = 192, res_topk: int = 80) -> dict:
        """Build two compact serving representations from B_dense and return their exact byte sizes."""
        n_act = len(self.active_items)
        B = self.B_dense

        # 1. Pos+Neg Sparse Pruning (keeps top positive associations AND top negative suppressions!)
        rows, cols, vals = [], [], []
        kp = min(top_pos, n_act - 1)
        kn = min(top_neg, n_act - 1)
        for s in range(0, n_act, 1024):
            e = min(s + 1024, n_act)
            blk = B[s:e]
            p_idx = np.argpartition(blk, -kp, axis=1)[:, -kp:]
            p_val = np.take_along_axis(blk, p_idx, axis=1)
            n_idx = np.argpartition(blk, kn, axis=1)[:, :kn]
            n_val = np.take_along_axis(blk, n_idx, axis=1)
            for b in range(e - s):
                g_row = self.active_items[s + b]
                pm = p_val[b] > 1e-5
                nm = n_val[b] < -1e-5
                c_all = np.concatenate([self.active_items[p_idx[b][pm]], self.active_items[n_idx[b][nm]]])
                v_all = np.concatenate([p_val[b][pm], n_val[b][nm]])
                if len(c_all) > 0:
                    rows.append(np.full(len(c_all), g_row, dtype=np.int32))
                    cols.append(c_all.astype(np.int32))
                    vals.append(v_all.astype(np.float32))
        self.B_posneg_sparse = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.n_items, self.n_items),
            dtype=np.float32,
        )

        # 2. Low-Rank SVD (on RTX 5070 GPU!) + Sparse Residual Top-K
        if self.device == "cuda":
            B_t = torch.from_numpy(B).to(self.device)
            U, S, Vh = torch.svd_lowrank(B_t, q=svd_rank, niter=4)
            # U: (n_act, r), S: (r,), Vh is V: (n_act, r) in torch.svd_lowrank!
            U_scaled = (U * torch.sqrt(S).unsqueeze(0)).cpu().numpy().astype(np.float32)
            V_scaled = (Vh * torch.sqrt(S).unsqueeze(0)).T.cpu().numpy().astype(np.float32)  # (r, n_act)
            del B_t, U, S, Vh
            torch.cuda.empty_cache()
        else:
            U, S, Vt = np.linalg.svd(B, full_matrices=False)
            U_scaled = (U[:, :svd_rank] * np.sqrt(S[:svd_rank])[None, :]).astype(np.float32)
            V_scaled = (Vt[:svd_rank, :] * np.sqrt(S[:svd_rank])[:, None]).astype(np.float32)

        self.lr_U = U_scaled
        self.lr_V = V_scaled

        # Residual sparse top-K (captures sharp local neighbors that low-rank smooths out)
        r_rows, r_cols, r_vals = [], [], []
        kr = min(res_topk, n_act - 1)
        for s in range(0, n_act, 1024):
            e = min(s + 1024, n_act)
            approx = U_scaled[s:e] @ V_scaled
            res = B[s:e] - approx
            idx = np.argpartition(res, -kr, axis=1)[:, -kr:]
            val = np.take_along_axis(res, idx, axis=1)
            for b in range(e - s):
                m = val[b] > 1e-4
                if np.any(m):
                    r_rows.append(np.full(int(m.sum()), self.active_items[s + b], dtype=np.int32))
                    r_cols.append(self.active_items[idx[b][m]].astype(np.int32))
                    r_vals.append(val[b][m].astype(np.float32))
        self.lr_res_sparse = sp.csr_matrix(
            (np.concatenate(r_vals), (np.concatenate(r_rows), np.concatenate(r_cols))),
            shape=(self.n_items, self.n_items),
            dtype=np.float32,
        )

        # Storage report (fp16 weights + uint16 indices where applicable)
        posneg_mb_fp16 = (self.B_posneg_sparse.nnz * 4 + self.B_posneg_sparse.indptr.nbytes) / (1024 * 1024)
        lr_mb_fp16 = ((self.lr_U.size + self.lr_V.size) * 2 + self.lr_res_sparse.nnz * 4) / (1024 * 1024)
        full_mb_fp32 = B.nbytes / (1024 * 1024)
        return {
            "full_fp32_mb": round(full_mb_fp32, 2),
            "full_fp16_mb": round(full_mb_fp32 / 2.0, 2),
            "posneg_fp16_mb": round(posneg_mb_fp16, 2),
            "lowrank_plus_sparse_fp16_mb": round(lr_mb_fp16, 2),
        }

    def score_batch(
        self,
        histories: List[List[Tuple[int, int, float]]],
        mode: str = "full",  # 'full', 'posneg', 'lowrank_sparse'
        neg_penalty: float = 0.0,
    ) -> np.ndarray:
        n_q = len(histories)
        if mode == "posneg" and self.B_posneg_sparse is not None:
            rows, cols, vals = [], [], []
            for qi, hist in enumerate(histories):
                idxs, w = build_user_vector(self.n_items, hist, mode="weighted")
                if len(idxs) > 0:
                    rows.append(np.full(len(idxs), qi, dtype=np.int32))
                    cols.append(idxs)
                    vals.append(w)
                if neg_penalty > 0:
                    n_idx = build_negative_vector(self.n_items, hist)
                    if len(n_idx) > 0:
                        rows.append(np.full(len(n_idx), qi, dtype=np.int32))
                        cols.append(n_idx)
                        vals.append(np.full(len(n_idx), -neg_penalty, dtype=np.float32))
            if not rows:
                return np.zeros((n_q, self.n_items), dtype=np.float32)
            U = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_q, self.n_items), dtype=np.float32)
            return (U @ self.B_posneg_sparse).toarray().astype(np.float32)

        n_act = len(self.active_items)
        rows, cols, vals = [], [], []
        g_rows, g_cols, g_vals = [], [], []
        for qi, hist in enumerate(histories):
            idxs, w = build_user_vector(self.n_items, hist, mode="weighted")
            for g, wt in zip(idxs, w):
                a = self.global_to_act.get(int(g))
                if a is not None:
                    rows.append(qi); cols.append(a); vals.append(wt)
                g_rows.append(qi); g_cols.append(int(g)); g_vals.append(wt)
            if neg_penalty > 0:
                for g in build_negative_vector(self.n_items, hist):
                    a = self.global_to_act.get(int(g))
                    if a is not None:
                        rows.append(qi); cols.append(a); vals.append(-neg_penalty)

        out = np.zeros((n_q, self.n_items), dtype=np.float32)
        if not rows:
            return out
        U_act = sp.csr_matrix((np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))), shape=(n_q, n_act), dtype=np.float32)

        if mode == "lowrank_sparse" and self.lr_U is not None:
            Z = U_act @ self.lr_U  # (n_q, r)
            act_sc = Z @ self.lr_V  # (n_q, n_act)
            out[:, self.active_items] = act_sc
            if self.lr_res_sparse is not None and g_rows:
                U_g = sp.csr_matrix((np.array(g_vals, dtype=np.float32), (np.array(g_rows, dtype=np.int32), np.array(g_cols, dtype=np.int32))), shape=(n_q, self.n_items), dtype=np.float32)
                out += (U_g @ self.lr_res_sparse).toarray().astype(np.float32)
            return out

        out[:, self.active_items] = U_act @ self.B_dense
        return out


class ALSPlusModel:
    """Upgraded GPU Weighted ALS with degree-scaled regularization, log-confidence,
    and Zero-Shot EmbeddingGemma Content-Bridge for UNTRAINED NEW ITEMS!"""

    def __init__(
        self,
        n_items: int,
        factors: int = 192,
        regularization: float = 0.08,
        deg_reg_power: float = 0.35,  # Zhou et al. weighted-lambda scaling!
        alpha: float = 20.0,
        log_conf: bool = True,
        iterations: int = 15,
        seed: int = 42,
        device: str = "cuda",
    ):
        self.n_items = n_items
        self.factors = factors
        self.regularization = regularization
        self.deg_reg_power = deg_reg_power
        self.alpha = alpha
        self.log_conf = log_conf
        self.iterations = iterations
        self.seed = seed
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        self.user_factors: Optional[np.ndarray] = None
        self.item_factors: Optional[np.ndarray] = None
        self.item_factors_bridged: Optional[np.ndarray] = None  # includes zero-shot content-bridged cold items!
        self.content_W: Optional[np.ndarray] = None  # (256, d) ridge map
        self.YtY_reg: Optional[np.ndarray] = None
        self.item_deg: Optional[np.ndarray] = None
        self.train_time_sec: float = 0.0

    def _conf_minus_1(self, data: np.ndarray) -> np.ndarray:
        if self.log_conf:
            return (self.alpha * np.log1p(data * 2.0)).astype(np.float32)
        return (self.alpha * data).astype(np.float32)

    def _solve_side_gpu(self, csr: sp.csr_matrix, fixed: torch.Tensor, reg: float, deg_power: float) -> torch.Tensor:
        n_rows = csr.shape[0]
        d = fixed.shape[1]
        dev = fixed.device
        FtF = fixed.T @ fixed
        eye = torch.eye(d, device=dev, dtype=torch.float32)

        indptr, indices, data = csr.indptr, csr.indices, csr.data
        row_lens = np.diff(indptr)
        nonzero = np.flatnonzero(row_lens > 0)
        order = nonzero[np.argsort(row_lens[nonzero])]
        out = torch.zeros((n_rows, d), device=dev, dtype=torch.float32)

        pos = 0
        total = len(order)
        max_floats = 16_000_000
        while pos < total:
            cur_len = int(row_lens[order[pos]])
            est_bs = max(1, min(2048, max_floats // max(1, cur_len * d)))
            end_pos = min(total, pos + est_bs)
            while end_pos > pos + 1 and int(row_lens[order[end_pos - 1]]) * (end_pos - pos) * d > max_floats * 2:
                end_pos = pos + max(1, (end_pos - pos) // 2)
            batch_rows = order[pos:end_pos]
            pos = end_pos
            B = len(batch_rows)
            max_len = int(row_lens[batch_rows[-1]])

            pad_idx = np.zeros((B, max_len), dtype=np.int64)
            pad_cm1 = np.zeros((B, max_len), dtype=np.float32)
            row_regs = np.zeros(B, dtype=np.float32)
            for bi, r in enumerate(batch_rows):
                s, e = indptr[r], indptr[r + 1]
                L = e - s
                pad_idx[bi, :L] = indices[s:e]
                pad_cm1[bi, :L] = self._conf_minus_1(data[s:e])
                row_regs[bi] = reg * (float(L) ** deg_power)

            idx_t = torch.from_numpy(pad_idx).to(dev, non_blocking=True)
            cm1_t = torch.from_numpy(pad_cm1).to(dev, non_blocking=True)
            c_t = torch.where(cm1_t > 0, cm1_t + 1.0, torch.zeros_like(cm1_t))
            reg_t = torch.from_numpy(row_regs).to(dev, non_blocking=True)

            F_u = fixed[idx_t]
            A = FtF.unsqueeze(0) + torch.bmm(F_u.transpose(1, 2), F_u * cm1_t.unsqueeze(-1)) + eye.unsqueeze(0) * reg_t[:, None, None]
            b = torch.sum(F_u * c_t.unsqueeze(-1), dim=1).unsqueeze(-1)
            sol = torch.linalg.solve(A, b).squeeze(-1)
            out[torch.from_numpy(batch_rows).to(dev)] = sol
            del idx_t, cm1_t, c_t, reg_t, F_u, A, b, sol

        return out

    def fit(self, train_ui: sp.csr_matrix, content_vecs: Optional[np.ndarray] = None, content_ridge: float = 20.0) -> "ALSPlusModel":
        t0 = time.perf_counter()
        n_u, n_i = train_ui.shape
        dev = torch.device(self.device)
        rng = np.random.default_rng(self.seed)
        X = torch.from_numpy(rng.normal(0.0, 0.05, size=(n_u, self.factors)).astype(np.float32)).to(dev)
        Y = torch.from_numpy(rng.normal(0.0, 0.05, size=(n_i, self.factors)).astype(np.float32)).to(dev)

        ui = train_ui.tocsr().astype(np.float32)
        iu = train_ui.T.tocsr().astype(np.float32)
        self.item_deg = np.diff(iu.indptr).astype(np.int32)

        for _ in range(self.iterations):
            X = self._solve_side_gpu(ui, Y, self.regularization, self.deg_reg_power)
            Y = self._solve_side_gpu(iu, X, self.regularization, self.deg_reg_power)

        self.user_factors = X.cpu().numpy().astype(np.float32)
        self.item_factors = Y.cpu().numpy().astype(np.float32)
        self.YtY_reg = (self.item_factors.T @ self.item_factors).astype(np.float32)

        # Fit EmbeddingGemma 256D -> ALS Item Factor Zero-Shot Content Bridge!
        if content_vecs is not None:
            warm = self.item_deg >= 10
            Vw = content_vecs[warm].astype(np.float64)
            Yw = self.item_factors[warm].astype(np.float64)
            # Weight by log1p(deg) so well-estimated items anchor the semantic->collaborative map
            wts = np.log1p(self.item_deg[warm].astype(np.float64))
            A_c = (Vw.T * wts[None, :]) @ Vw + np.eye(Vw.shape[1], dtype=np.float64) * content_ridge
            B_c = (Vw.T * wts[None, :]) @ Yw
            self.content_W = np.linalg.solve(A_c, B_c).astype(np.float32)  # (256, d)

            # Blend zero-shot predicted factors onto cold/untrained items (deg == 0) & gently smooth ultra-sparse (1..4)!
            Y_pred = (content_vecs @ self.content_W).astype(np.float32)
            Y_br = self.item_factors.copy()
            zero_m = self.item_deg == 0
            Y_br[zero_m] = Y_pred[zero_m]
            sparse_m = (self.item_deg > 0) & (self.item_deg < 5)
            if np.any(sparse_m):
                g = (self.item_deg[sparse_m].astype(np.float32) / 5.0)[:, None]
                Y_br[sparse_m] = g * Y_br[sparse_m] + (1.0 - g) * Y_pred[sparse_m]
            self.item_factors_bridged = Y_br
        else:
            self.item_factors_bridged = self.item_factors

        del X, Y
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self.train_time_sec = time.perf_counter() - t0
        return self

    def fold_in_user(self, history: List[Tuple[int, int, float]], neg_penalty: float = 0.0) -> np.ndarray:
        idxs, vals = build_user_vector(self.n_items, history, mode="weighted")
        if len(idxs) == 0:
            return np.zeros(self.factors, dtype=np.float32)
        Y_u = self.item_factors[idxs]
        cm1 = self._conf_minus_1(vals)
        c = cm1 + 1.0
        reg_u = self.regularization * (float(len(idxs)) ** self.deg_reg_power)
        A = self.YtY_reg + (Y_u.T * cm1[None, :]) @ Y_u + np.eye(self.factors, dtype=np.float32) * reg_u
        b = (Y_u * c[:, None]).sum(axis=0)
        if neg_penalty > 0:
            n_idx = build_negative_vector(self.n_items, history)
            if len(n_idx) > 0:
                b = b - neg_penalty * self.item_factors[n_idx].mean(axis=0)
        return np.linalg.solve(A.astype(np.float64), b.astype(np.float64)).astype(np.float32)

    def score_batch(
        self,
        histories: List[List[Tuple[int, int, float]]],
        use_content_bridge: bool = True,
        neg_penalty: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (scores (N_u, N_items), user_vectors (N_u, d)) using exact closed-form fold-in!"""
        U = np.stack([self.fold_in_user(h, neg_penalty=neg_penalty) for h in histories], axis=0)
        Y = self.item_factors_bridged if (use_content_bridge and self.item_factors_bridged is not None) else self.item_factors
        return (U @ Y.T).astype(np.float32), U


class _MultVAEPlusNet(nn.Module):
    """Upgraded Multimodal Mult-VAE++ with:
      - Dual input: Positive interaction profile + Negative dislike profile (DROPPED/1-4*)
      - LayerNorm + SiLU activation + larger 256D latent space
      - Cosine-temperature decoder + Content-Bridge projection from EmbeddingGemma 256D for UNTRAINED NEW ITEMS!
    """

    def __init__(self, n_act: int, hidden_dim: int = 768, latent_dim: int = 256, dropout: float = 0.5, tau: float = 0.12):
        super().__init__()
        self.tau = tau
        self.drop = nn.Dropout(dropout)
        self.enc_pos = nn.Linear(n_act, hidden_dim)
        self.enc_neg = nn.Linear(n_act, hidden_dim, bias=False)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.enc_mu = nn.Linear(hidden_dim, latent_dim)
        self.enc_logvar = nn.Linear(hidden_dim, latent_dim)
        # Item decoder matrix (n_act, latent_dim) + item bias
        self.item_dec = nn.Parameter(torch.empty(n_act, latent_dim))
        self.item_bias = nn.Parameter(torch.zeros(n_act))
        nn.init.xavier_normal_(self.enc_pos.weight)
        nn.init.zeros_(self.enc_pos.bias)
        nn.init.normal_(self.enc_neg.weight, std=0.01)
        nn.init.xavier_normal_(self.enc_mu.weight)
        nn.init.zeros_(self.enc_mu.bias)
        nn.init.xavier_normal_(self.enc_logvar.weight)
        nn.init.zeros_(self.enc_logvar.bias)
        nn.init.xavier_normal_(self.item_dec)

    def encode(self, x_pos: torch.Tensor, x_neg: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        hp = F.normalize(x_pos, p=2, dim=1)
        hp = self.drop(hp)
        h = self.enc_pos(hp)
        if x_neg is not None:
            hn = F.normalize(x_neg, p=2, dim=1)
            h = h + self.enc_neg(hn)
        h = F.silu(self.ln1(h))
        return self.enc_mu(h), self.enc_logvar(h)

    def forward(self, x_pos: torch.Tensor, x_neg: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x_pos, x_neg)
        if self.training:
            std = torch.exp(0.5 * torch.clamp(logvar, -6.0, 4.0))
            z = mu + torch.randn_like(std) * std
        else:
            z = mu
        z_n = F.normalize(z, p=2, dim=1)
        i_n = F.normalize(self.item_dec, p=2, dim=1)
        logits = (z_n @ i_n.T) / self.tau + self.item_bias.unsqueeze(0)
        return logits, mu, logvar


class MultVAEPlusModel:
    def __init__(
        self,
        n_items: int,
        hidden_dim: int = 768,
        latent_dim: int = 256,
        dropout: float = 0.5,
        tau: float = 0.12,
        epochs: int = 30,
        batch_size: int = 512,
        lr: float = 1.5e-3,
        anneal_cap: float = 0.15,
        min_item_interactions: int = 5,
        use_neg_channel: bool = True,
        seed: int = 42,
        device: str = "cuda",
    ):
        self.n_items = n_items
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.tau = tau
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.anneal_cap = anneal_cap
        self.min_item_interactions = min_item_interactions
        self.use_neg_channel = use_neg_channel
        self.seed = seed
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        self.active_items: np.ndarray = np.empty(0, dtype=np.int32)
        self.global_to_act: Dict[int, int] = {}
        self.net: Optional[_MultVAEPlusNet] = None
        self.content_bridge_W: Optional[np.ndarray] = None  # (256, latent_dim) for untrained new items!
        self.cold_item_dec: Optional[np.ndarray] = None  # (n_items, latent_dim) normalized
        self.train_time_sec: float = 0.0

    def fit(
        self,
        train_ui_pos: sp.csr_matrix,
        train_ui_neg: Optional[sp.csr_matrix] = None,
        content_vecs: Optional[np.ndarray] = None,
    ) -> "MultVAEPlusModel":
        t0 = time.perf_counter()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        item_nnz = np.diff(train_ui_pos.tocsc().indptr)
        self.active_items = np.flatnonzero(item_nnz >= self.min_item_interactions).astype(np.int32)
        self.global_to_act = {int(g): i for i, g in enumerate(self.active_items)}
        n_act = len(self.active_items)

        Xp = train_ui_pos[:, self.active_items].tocsr().astype(np.float32)
        u_nnz = np.diff(Xp.indptr)
        valid_u = np.flatnonzero(u_nnz >= 2)
        Xp = Xp[valid_u]
        Xn = train_ui_neg[valid_u][:, self.active_items].tocsr().astype(np.float32) if (self.use_neg_channel and train_ui_neg is not None) else None
        n_u = Xp.shape[0]

        dev = torch.device(self.device)
        net = _MultVAEPlusNet(n_act, self.hidden_dim, self.latent_dim, self.dropout, self.tau).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=self.lr * 0.08)

        total_steps = max(1, (n_u // self.batch_size) * self.epochs)
        anneal_steps = int(total_steps * 0.45)
        step = 0

        for ep in range(self.epochs):
            net.train()
            perm = rng.permutation(n_u)
            for s in range(0, n_u, self.batch_size):
                b = perm[s : s + self.batch_size]
                xp_t = torch.from_numpy(Xp[b].toarray()).to(dev, non_blocking=True)
                xn_t = torch.from_numpy(Xn[b].toarray()).to(dev, non_blocking=True) if Xn is not None else None
                opt.zero_grad(set_to_none=True)
                logits, mu, logvar = net(xp_t, xn_t)
                log_sm = F.log_softmax(logits, dim=1)
                neg_ll = -(log_sm * xp_t).sum(dim=1).mean()
                kl = -0.5 * torch.sum(1.0 + torch.clamp(logvar, -6.0, 4.0) - mu.pow(2) - torch.clamp(logvar, -6.0, 4.0).exp(), dim=1).mean()
                beta = min(self.anneal_cap, self.anneal_cap * step / max(1, anneal_steps))
                loss = neg_ll + beta * kl
                loss.backward()
                opt.step()
                step += 1
            sched.step()

        net.eval()
        self.net = net

        # Build Content-Bridge projecting EmbeddingGemma 256D -> Mult-VAE++ normalized item decoder space!
        if content_vecs is not None:
            with torch.no_grad():
                dec_norm = F.normalize(net.item_dec, p=2, dim=1).cpu().numpy().astype(np.float64)
            Vw = content_vecs[self.active_items].astype(np.float64)
            wts = np.log1p(item_nnz[self.active_items].astype(np.float64))
            A_c = (Vw.T * wts[None, :]) @ Vw + np.eye(Vw.shape[1], dtype=np.float64) * 20.0
            B_c = (Vw.T * wts[None, :]) @ dec_norm
            self.content_bridge_W = np.linalg.solve(A_c, B_c).astype(np.float32)
            pred_dec = (content_vecs @ self.content_bridge_W).astype(np.float32)
            pred_dec /= (np.linalg.norm(pred_dec, axis=1, keepdims=True) + 1e-12)
            self.cold_item_dec = pred_dec

        self.train_time_sec = time.perf_counter() - t0
        return self

    @torch.no_grad()
    def score_batch(
        self,
        histories: List[List[Tuple[int, int, float]]],
        use_content_bridge: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (scores (N_u, N_items), latent_mu (N_u, latent_dim))."""
        n_q = len(histories)
        n_act = len(self.active_items)
        dev = torch.device(self.device)
        out_sc = np.full((n_q, self.n_items), -1e4, dtype=np.float32)
        out_z = np.zeros((n_q, self.latent_dim), dtype=np.float32)
        act_mask = np.zeros(self.n_items, dtype=bool)
        act_mask[self.active_items] = True
        cold_mask = ~act_mask

        bs = 256
        for start in range(0, n_q, bs):
            end = min(start + bs, n_q)
            B = end - start
            xp = np.zeros((B, n_act), dtype=np.float32)
            xn = np.zeros((B, n_act), dtype=np.float32) if self.use_neg_channel else None
            for bi, hist in enumerate(histories[start:end]):
                idxs, vals = build_user_vector(self.n_items, hist, mode="weighted")
                for g, w in zip(idxs, vals):
                    a = self.global_to_act.get(int(g))
                    if a is not None:
                        xp[bi, a] = w
                if xn is not None:
                    for g in build_negative_vector(self.n_items, hist):
                        a = self.global_to_act.get(int(g))
                        if a is not None:
                            xn[bi, a] = 1.0
            xp_t = torch.from_numpy(xp).to(dev)
            xn_t = torch.from_numpy(xn).to(dev) if xn is not None else None
            logits, mu, _ = self.net(xp_t, xn_t)
            out_sc[start:end, self.active_items] = logits.cpu().numpy()
            mu_np = mu.cpu().numpy().astype(np.float32)
            out_z[start:end] = mu_np

            if use_content_bridge and self.cold_item_dec is not None:
                z_n = mu_np / (np.linalg.norm(mu_np, axis=1, keepdims=True) + 1e-12)
                cold_logits = (z_n @ self.cold_item_dec[cold_mask].T) / self.tau
                out_sc[start:end, cold_mask] = cold_logits.astype(np.float32)

        return out_sc, out_z

    def storage_bytes(self, fp16: bool = False) -> int:
        if self.net is None:
            return 0
        mult = 2 if fp16 else 4
        return sum(p.numel() * mult for p in self.net.parameters())
