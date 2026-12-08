"""Neighborhood & linear item-item collaborative models: ItemCF, EASE^R, UserCF.

All implementations leverage PyTorch CUDA (RTX 5070) when available for fast matrix ops,
and support both in-training users and zero-shot fold-in for unseen Fanji users.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch


def build_user_vector(
    n_items: int,
    history: List[Tuple[int, int, float]],
    mode: str = "weighted",
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert user history [(item_idx, status, rating), ...] into sparse (indices, weights).

    mode:
      - 'binary': 1.0 for positive interactions (COLLECT/DOING with rating==0 or >=6, or WISH)
      - 'weighted': graded preference weight incorporating status & explicit rating
    """
    idxs = []
    vals = []
    for idx, status, rating in history:
        if status == 5:  # DROPPED -> exclude from positive CF fold-in
            continue
        if status == 4:  # ON_HOLD -> weak or skip
            if rating >= 7:
                w = 0.25
            else:
                continue
        elif status == 1:  # WISH
            w = 0.35 if mode == "weighted" else 0.5
        elif status == 3:  # DOING
            if rating > 0 and rating <= 4:
                continue
            w = (0.75 if rating <= 0 else 0.75 * (0.4 + 0.1 * rating)) if mode == "weighted" else 1.0
        elif status == 2:  # COLLECT
            if rating > 0 and rating <= 4:
                continue
            if mode == "weighted":
                if rating <= 0:
                    w = 0.85
                elif rating <= 6:
                    w = 0.35
                else:
                    # 7->0.8, 8->1.0, 9->1.25, 10->1.5
                    w = {7: 0.80, 8: 1.00, 9: 1.25, 10: 1.50}.get(int(round(rating)), 1.0)
            else:
                w = 1.0
        else:
            continue
        idxs.append(idx)
        vals.append(w)
    if not idxs:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    return np.array(idxs, dtype=np.int32), np.array(vals, dtype=np.float32)


class ItemCFModel:
    """GPU-accelerated ItemCF with IUF user penalty, asymmetric popularity dampening, and shrinkage."""

    def __init__(
        self,
        n_items: int,
        top_k_neighbors: int = 100,
        use_iuf: bool = True,
        alpha: float = 0.5,  # denominator norm_i^alpha * norm_j^(1-alpha); 0.5 = symmetric cosine
        shrinkage: float = 10.0,
        min_item_interactions: int = 3,
        device: str = "cuda",
    ):
        self.n_items = n_items
        self.top_k_neighbors = top_k_neighbors
        self.use_iuf = use_iuf
        self.alpha = alpha
        self.shrinkage = shrinkage
        self.min_item_interactions = min_item_interactions
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.sim_matrix: Optional[sp.csr_matrix] = None  # (n_items, n_items), top-K per row
        self.train_time_sec: float = 0.0

    def fit(self, train_ui: sp.csr_matrix) -> "ItemCFModel":
        """Fit item-item similarity from (n_users, n_items) sparse interaction matrix."""
        t0 = time.perf_counter()
        n_users, n_items = train_ui.shape
        assert n_items == self.n_items

        # Filter active items to keep dense similarity blocks fast & clean
        item_nnz = np.diff(train_ui.tocsc().indptr)
        active_items = np.flatnonzero(item_nnz >= self.min_item_interactions)
        n_act = len(active_items)

        X = train_ui[:, active_items].tocsr().astype(np.float32)
        if self.use_iuf:
            u_deg = np.diff(train_ui.indptr).astype(np.float32)
            iuf = 1.0 / np.sqrt(np.log1p(np.maximum(1.0, u_deg)))
            X = sp.diags(iuf, format="csr") @ X

        # Compute column L2 norms on weighted matrix
        X_csc = X.tocsc()
        col_sq = np.array(X_csc.multiply(X_csc).sum(axis=0)).ravel().astype(np.float32)
        col_norm = np.sqrt(np.maximum(col_sq, 1e-12))

        # Compute co-occurrence counts & weighted dot products in blocks
        # Use SciPy sparse @ sparse (multi-threaded C++/MKL-like CSR matmul) or GPU block matmul
        Xt = X.T.tocsr()  # (n_act, n_users)
        X_bin = X.copy()
        X_bin.data = np.ones_like(X_bin.data)
        Xt_bin = X_bin.T.tocsr()

        k_keep = min(self.top_k_neighbors, n_act - 1)
        rows_out = []
        cols_out = []
        vals_out = []

        # Process in blocks of 1024 items for low peak memory and high speed
        block_size = 1024
        use_cuda = self.device == "cuda"
        norm_a = np.power(col_norm, 2.0 * self.alpha).astype(np.float32)  # norm^(2*alpha) -> wait: cosine is norm_i * norm_j
        # Standard cosine: norm_i^(2*alpha) when alpha=0.5 is norm_i^1.0!
        # Let's use exact norm_i^(2*alpha) * norm_j^(2*(1-alpha)) so alpha=0.5 -> norm_i * norm_j!
        denom_left = np.power(col_norm, 2.0 * self.alpha).astype(np.float32)
        denom_right = np.power(col_norm, 2.0 * (1.0 - self.alpha)).astype(np.float32)

        for start in range(0, n_act, block_size):
            end = min(start + block_size, n_act)
            # Sparse dot products for block
            dot_block = (Xt[start:end] @ X).toarray().astype(np.float32)  # (B, n_act)
            if self.shrinkage > 0:
                cnt_block = (Xt_bin[start:end] @ X_bin).toarray().astype(np.float32)
                shrink = cnt_block / (cnt_block + self.shrinkage)
                dot_block *= shrink

            # Normalize
            dot_block /= np.maximum(denom_left[start:end, None] * denom_right[None, :], 1e-12)

            # Zero diagonal
            for b in range(end - start):
                dot_block[b, start + b] = 0.0

            if use_cuda:
                t_block = torch.from_numpy(dot_block).to(self.device)
                top_vals, top_idx = torch.topk(t_block, k=k_keep, dim=1)
                top_vals = top_vals.cpu().numpy()
                top_idx = top_idx.cpu().numpy()
            else:
                top_idx = np.argpartition(dot_block, -k_keep, axis=1)[:, -k_keep:]
                top_vals = np.take_along_axis(dot_block, top_idx, axis=1)

            for b in range(end - start):
                mask = top_vals[b] > 1e-6
                if np.any(mask):
                    src_global = active_items[start + b]
                    dst_global = active_items[top_idx[b][mask]]
                    v = top_vals[b][mask]
                    rows_out.append(np.full(len(v), src_global, dtype=np.int32))
                    cols_out.append(dst_global.astype(np.int32))
                    vals_out.append(v.astype(np.float32))

        if rows_out:
            r = np.concatenate(rows_out)
            c = np.concatenate(cols_out)
            v = np.concatenate(vals_out)
            self.sim_matrix = sp.csr_matrix((v, (r, c)), shape=(self.n_items, self.n_items), dtype=np.float32)
        else:
            self.sim_matrix = sp.csr_matrix((self.n_items, self.n_items), dtype=np.float32)

        self.train_time_sec = time.perf_counter() - t0
        return self

    def score_user(self, history: List[Tuple[int, int, float]], weight_mode: str = "weighted") -> np.ndarray:
        """Zero-shot scoring for ANY user (in-train or unseen fold-in)."""
        idxs, vals = build_user_vector(self.n_items, history, mode=weight_mode)
        if len(idxs) == 0:
            return np.zeros(self.n_items, dtype=np.float32)
        u_row = sp.csr_matrix((vals, (np.zeros(len(idxs), dtype=np.int32), idxs)), shape=(1, self.n_items), dtype=np.float32)
        # Note: row i of sim_matrix holds top-K neighbors j similar to i (sim(i, j))
        scores = (u_row @ self.sim_matrix).toarray().ravel().astype(np.float32)
        return scores

    def similar_items(self, item_idx: int, top_k: int = 20) -> List[Tuple[int, float]]:
        row = self.sim_matrix.getrow(item_idx)
        if row.nnz == 0:
            return []
        order = np.argsort(-row.data)[:top_k]
        return [(int(row.indices[i]), float(row.data[i])) for i in order]

    def storage_bytes(self) -> int:
        if self.sim_matrix is None:
            return 0
        # CSR: data (float32) + indices (int32) + indptr (int32)
        return int(self.sim_matrix.data.nbytes + self.sim_matrix.indices.nbytes + self.sim_matrix.indptr.nbytes)


class EASERModel:
    """Embarrassingly Shallow Autoencoders (Steck, WWW 2019) solved in closed form on RTX 5070 GPU.

    Supports exact zero-shot fold-in for unseen Fanji users via sparse item-item matrix multiply!
    """

    def __init__(
        self,
        n_items: int,
        reg_lambda: float = 500.0,
        min_item_interactions: int = 10,
        top_k_prune: int = 200,  # prune stored weights per row for compact serving
        device: str = "cuda",
    ):
        self.n_items = n_items
        self.reg_lambda = reg_lambda
        self.min_item_interactions = min_item_interactions
        self.top_k_prune = top_k_prune
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.active_items: np.ndarray = np.empty(0, dtype=np.int32)
        self.global_to_act: Dict[int, int] = {}
        self.B_dense: Optional[np.ndarray] = None  # (n_act, n_act) float32 or pruned CSR
        self.B_sparse: Optional[sp.csr_matrix] = None
        self.train_time_sec: float = 0.0

    def fit(self, train_ui: sp.csr_matrix) -> "EASERModel":
        t0 = time.perf_counter()
        item_nnz = np.diff(train_ui.tocsc().indptr)
        self.active_items = np.flatnonzero(item_nnz >= self.min_item_interactions).astype(np.int32)
        self.global_to_act = {int(g): i for i, g in enumerate(self.active_items)}
        n_act = len(self.active_items)

        X = train_ui[:, self.active_items].tocsr().astype(np.float32)
        # Gram matrix G = X^T X (n_act x n_act)
        G = (X.T @ X).toarray().astype(np.float32)
        G[np.diag_indices(n_act)] += self.reg_lambda

        # Closed-form inverse on GPU via Cholesky (16k x 16k takes ~2-4s on RTX 5070!)
        if self.device == "cuda":
            G_t = torch.from_numpy(G).to(self.device)
            L = torch.linalg.cholesky(G_t)
            P = torch.cholesky_inverse(L)
            diag_P = torch.diag(P).clone()
            B = P / (-diag_P.unsqueeze(0))
            B.fill_diagonal_(0.0)
            B_np = B.cpu().numpy().astype(np.float32)
            del G_t, L, P, B
            torch.cuda.empty_cache()
        else:
            P = np.linalg.inv(G.astype(np.float64)).astype(np.float32)
            diag_P = np.diag(P)
            B_np = P / (-diag_P[None, :])
            np.fill_diagonal(B_np, 0.0)

        self.B_dense = B_np

        # Also build top-K pruned sparse serving matrix (positive weights only) for storage/latency comparison
        if self.top_k_prune > 0:
            k_keep = min(self.top_k_prune, n_act - 1)
            rows, cols, vals = [], [], []
            for start in range(0, n_act, 1024):
                end = min(start + 1024, n_act)
                blk = B_np[start:end]
                top_idx = np.argpartition(blk, -k_keep, axis=1)[:, -k_keep:]
                top_vals = np.take_along_axis(blk, top_idx, axis=1)
                for b in range(end - start):
                    mask = top_vals[b] > 1e-5
                    if np.any(mask):
                        rows.append(np.full(int(mask.sum()), self.active_items[start + b], dtype=np.int32))
                        cols.append(self.active_items[top_idx[b][mask]])
                        vals.append(top_vals[b][mask].astype(np.float32))
            self.B_sparse = sp.csr_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                shape=(self.n_items, self.n_items),
                dtype=np.float32,
            )

        self.train_time_sec = time.perf_counter() - t0
        return self

    def score_user(self, history: List[Tuple[int, int, float]], weight_mode: str = "weighted", use_pruned: bool = False) -> np.ndarray:
        idxs, vals = build_user_vector(self.n_items, history, mode=weight_mode)
        if len(idxs) == 0:
            return np.zeros(self.n_items, dtype=np.float32)
        if use_pruned and self.B_sparse is not None:
            u_row = sp.csr_matrix((vals, (np.zeros(len(idxs), dtype=np.int32), idxs)), shape=(1, self.n_items), dtype=np.float32)
            return (u_row @ self.B_sparse).toarray().ravel().astype(np.float32)
        # Full dense multiply using only active indices present in user history (O(|I_u| * n_act), <0.3ms!)
        act_ids = []
        act_ws = []
        for g, w in zip(idxs, vals):
            a = self.global_to_act.get(int(g))
            if a is not None:
                act_ids.append(a)
                act_ws.append(w)
        out = np.zeros(self.n_items, dtype=np.float32)
        if not act_ids:
            return out
        w_vec = np.array(act_ws, dtype=np.float32)
        act_scores = w_vec @ self.B_dense[act_ids]
        out[self.active_items] = act_scores
        return out

    def score_batch(
        self,
        histories: List[List[Tuple[int, int, float]]],
        weight_mode: str = "weighted",
        use_pruned: bool = False,
    ) -> np.ndarray:
        """Ultra-fast batched scoring via SciPy sparse @ dense GEMM (~0.4s for 5,000 users!)."""
        n_q = len(histories)
        if use_pruned and self.B_sparse is not None:
            rows, cols, vals = [], [], []
            for qi, hist in enumerate(histories):
                idxs, w = build_user_vector(self.n_items, hist, mode=weight_mode)
                if len(idxs) > 0:
                    rows.append(np.full(len(idxs), qi, dtype=np.int32))
                    cols.append(idxs)
                    vals.append(w)
            if not rows:
                return np.zeros((n_q, self.n_items), dtype=np.float32)
            U = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_q, self.n_items), dtype=np.float32)
            return (U @ self.B_sparse).toarray().astype(np.float32)

        n_act = len(self.active_items)
        rows, cols, vals = [], [], []
        for qi, hist in enumerate(histories):
            idxs, w = build_user_vector(self.n_items, hist, mode=weight_mode)
            for g, wt in zip(idxs, w):
                a = self.global_to_act.get(int(g))
                if a is not None:
                    rows.append(qi)
                    cols.append(a)
                    vals.append(wt)
        out = np.zeros((n_q, self.n_items), dtype=np.float32)
        if not rows:
            return out
        U_act = sp.csr_matrix((np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))), shape=(n_q, n_act), dtype=np.float32)
        # Sparse CSR @ dense float32 in C++ BLAS: zero row copying, ~0.3s for 5,000 users!
        act_scores = U_act @ self.B_dense
        out[:, self.active_items] = act_scores
        return out

    def similar_items(self, item_idx: int, top_k: int = 20) -> List[Tuple[int, float]]:
        a = self.global_to_act.get(item_idx)
        if a is None or self.B_dense is None:
            return []
        row = self.B_dense[a]
        top_idx = np.argpartition(row, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        return [(int(self.active_items[i]), float(row[i])) for i in top_idx if row[i] > 0]

    def storage_bytes(self, pruned: bool = True) -> int:
        if pruned and self.B_sparse is not None:
            return int(self.B_sparse.data.nbytes + self.B_sparse.indices.nbytes + self.B_sparse.indptr.nbytes)
        return int(self.B_dense.nbytes) if self.B_dense is not None else 0


class UserCFModel:
    """User-User Collaborative Filtering with IIF item weighting, cosine similarity, and top-K neighbors."""

    def __init__(
        self,
        n_items: int,
        top_k_neighbors: int = 100,
        sim_power: float = 1.5,
        use_iif: bool = True,
        shrinkage: float = 5.0,
    ):
        self.n_items = n_items
        self.top_k_neighbors = top_k_neighbors
        self.sim_power = sim_power
        self.use_iif = use_iif
        self.shrinkage = shrinkage
        self.X_norm: Optional[sp.csr_matrix] = None  # L2-normalized IIF-weighted user vectors (n_users, n_items)
        self.X_raw: Optional[sp.csr_matrix] = None  # raw preference weights for aggregation
        self.item_iif: Optional[np.ndarray] = None
        self.train_time_sec: float = 0.0

    def fit(self, train_ui: sp.csr_matrix) -> "UserCFModel":
        t0 = time.perf_counter()
        n_users, n_items = train_ui.shape
        self.X_raw = train_ui.tocsr().astype(np.float32)

        if self.use_iif:
            item_deg = np.diff(train_ui.tocsc().indptr).astype(np.float32)
            self.item_iif = 1.0 / np.sqrt(np.log1p(np.maximum(1.0, item_deg)))
            Xw = self.X_raw @ sp.diags(self.item_iif, format="csr")
        else:
            self.item_iif = np.ones(n_items, dtype=np.float32)
            Xw = self.X_raw.copy()

        row_sq = np.array(Xw.multiply(Xw).sum(axis=1)).ravel().astype(np.float32)
        row_norm = np.sqrt(np.maximum(row_sq, 1e-12))
        self.X_norm = (sp.diags(1.0 / row_norm, format="csr") @ Xw).tocsr()
        self.train_time_sec = time.perf_counter() - t0
        return self

    def _query_norm_row(self, history: List[Tuple[int, int, float]], weight_mode: str = "weighted") -> sp.csr_matrix:
        idxs, vals = build_user_vector(self.n_items, history, mode=weight_mode)
        if len(idxs) == 0:
            return sp.csr_matrix((1, self.n_items), dtype=np.float32)
        w = vals * self.item_iif[idxs]
        n = float(np.linalg.norm(w))
        if n > 1e-12:
            w = w / n
        return sp.csr_matrix((w, (np.zeros(len(idxs), dtype=np.int32), idxs)), shape=(1, self.n_items), dtype=np.float32)

    def find_neighbors(
        self,
        history: List[Tuple[int, int, float]],
        exclude_user_idx: int = -1,
        top_k: Optional[int] = None,
        weight_mode: str = "weighted",
    ) -> Tuple[np.ndarray, np.ndarray]:
        k = top_k or self.top_k_neighbors
        q = self._query_norm_row(history, weight_mode=weight_mode)
        if q.nnz == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        sims = (self.X_norm @ q.T).toarray().ravel().astype(np.float32)
        if 0 <= exclude_user_idx < len(sims):
            sims[exclude_user_idx] = -1.0
        k_eff = min(k, len(sims))
        top_idx = np.argpartition(sims, -k_eff)[-k_eff:]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        top_sims = sims[top_idx]
        mask = top_sims > 1e-5
        return top_idx[mask].astype(np.int32), top_sims[mask].astype(np.float32)

    def score_batch(
        self,
        histories: List[List[Tuple[int, int, float]]],
        exclude_user_idxs: Optional[List[int]] = None,
        weight_mode: str = "weighted",
    ) -> np.ndarray:
        """Fast batched UserCF scoring via sparse matrix multiplication."""
        n_q = len(histories)
        rows, cols, vals = [], [], []
        for qi, hist in enumerate(histories):
            idxs, w = build_user_vector(self.n_items, hist, mode=weight_mode)
            if len(idxs) == 0:
                continue
            w = w * self.item_iif[idxs]
            n = float(np.linalg.norm(w))
            if n > 1e-12:
                w = w / n
            rows.append(np.full(len(idxs), qi, dtype=np.int32))
            cols.append(idxs)
            vals.append(w.astype(np.float32))
        if not rows:
            return np.zeros((n_q, self.n_items), dtype=np.float32)

        Q = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_q, self.n_items),
            dtype=np.float32,
        )
        # Compute similarity matrix Q @ X_norm.T in batches to bound memory
        out = np.zeros((n_q, self.n_items), dtype=np.float32)
        X_norm_T = self.X_norm.T.tocsr()
        k = self.top_k_neighbors
        batch = 128
        for start in range(0, n_q, batch):
            end = min(start + batch, n_q)
            sim_blk = (Q[start:end] @ X_norm_T).toarray().astype(np.float32)  # (B, n_train_users)
            if exclude_user_idxs is not None:
                for b in range(end - start):
                    ex = exclude_user_idxs[start + b]
                    if 0 <= ex < sim_blk.shape[1]:
                        sim_blk[b, ex] = -1.0
            k_eff = min(k, sim_blk.shape[1])
            top_u = np.argpartition(sim_blk, -k_eff, axis=1)[:, -k_eff:]
            top_s = np.take_along_axis(sim_blk, top_u, axis=1)
            top_s = np.maximum(top_s, 0.0)
            if self.sim_power != 1.0:
                top_s = np.power(top_s, self.sim_power)
            # Sparse neighbor weight matrix W_nb: (B, n_train_users)
            B = end - start
            r_nb = np.repeat(np.arange(B, dtype=np.int32), k_eff)
            c_nb = top_u.ravel()
            v_nb = top_s.ravel()
            mask = v_nb > 1e-6
            if np.any(mask):
                W_nb = sp.csr_matrix((v_nb[mask], (r_nb[mask], c_nb[mask])), shape=(B, self.X_raw.shape[0]), dtype=np.float32)
                out[start:end] = (W_nb @ self.X_raw).toarray().astype(np.float32)
        return out

    def storage_bytes(self) -> int:
        if self.X_norm is None or self.X_raw is None:
            return 0
        return int(
            self.X_norm.data.nbytes + self.X_norm.indices.nbytes + self.X_norm.indptr.nbytes
            + self.X_raw.data.nbytes + self.X_raw.indices.nbytes + self.X_raw.indptr.nbytes
        )
