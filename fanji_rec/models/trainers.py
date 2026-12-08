"""GPU-accelerated training models for Fanji Recommendation Core 3.0:
  - EDLAEModel (Steck, KDD 2020) with LowRank SVD + SparseResidual compression
  - ALSPlusModel (Weighted Degree-Scaled GPU ALS + EmbeddingGemma 256D Zero-Shot Bridge)
  - MultVAEPlusModel (Dual Pos/Neg Encoder + LayerNorm/SiLU + Cosine Decoder + Zero-Shot Bridge)

NOTE: This module requires PyTorch and is ONLY imported during offline GPU/CPU training.
Production CPU serving (`fanji_rec.pack.Core30ServingEngine`) has ZERO PyTorch dependency.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..scoring import build_negative_indices, build_user_vector


class EDLAEModel:
    """Emphasized Denoising Linear Autoencoder (Steck, KDD 2020) solved in closed form on GPU."""

    def __init__(
        self,
        n_items: int,
        reg_lambda: float = 80.0,
        dropout_p: float = 0.60,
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
        self.B_dense: Optional[np.ndarray] = None
        self.lr_U: Optional[np.ndarray] = None
        self.lr_V: Optional[np.ndarray] = None
        self.lr_res_sparse: Optional[sp.csr_matrix] = None
        self.train_time_sec: float = 0.0

    def fit(self, train_ui: sp.csr_matrix) -> "EDLAEModel":
        t0 = time.perf_counter()
        item_nnz = np.diff(train_ui.tocsc().indptr)
        self.active_items = np.flatnonzero(item_nnz >= self.min_item_interactions).astype(np.int32)
        self.global_to_act = {int(g): i for i, g in enumerate(self.active_items)}
        n_act = len(self.active_items)

        X = train_ui[:, self.active_items].tocsr().astype(np.float32)
        G = (X.T @ X).toarray().astype(np.float32)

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

    def build_compressed_variants(self, svd_rank: int = 192, res_topk: int = 80) -> dict:
        n_act = len(self.active_items)
        B = self.B_dense
        assert B is not None

        eff_rank = min(svd_rank, max(1, n_act - 1))
        if self.device == "cuda":
            B_t = torch.from_numpy(B).to(self.device)
            U, S, Vh = torch.svd_lowrank(B_t, q=eff_rank, niter=4)
            U_scaled = (U * torch.sqrt(S).unsqueeze(0)).cpu().numpy().astype(np.float32)
            V_scaled = (Vh * torch.sqrt(S).unsqueeze(0)).T.cpu().numpy().astype(np.float32)
            del B_t, U, S, Vh
            torch.cuda.empty_cache()
        else:
            U, S, Vt = np.linalg.svd(B, full_matrices=False)
            U_scaled = (U[:, :eff_rank] * np.sqrt(S[:eff_rank])[None, :]).astype(np.float32)
            V_scaled = (Vt[:eff_rank, :] * np.sqrt(S[:eff_rank])[:, None]).astype(np.float32)

        self.lr_U = U_scaled
        self.lr_V = V_scaled

        r_rows, r_cols, r_vals = [], [], []
        kr = min(res_topk, max(1, n_act - 1))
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
        if r_vals:
            self.lr_res_sparse = sp.csr_matrix(
                (np.concatenate(r_vals), (np.concatenate(r_rows), np.concatenate(r_cols))),
                shape=(self.n_items, self.n_items),
                dtype=np.float32,
            )
        else:
            self.lr_res_sparse = sp.csr_matrix((self.n_items, self.n_items), dtype=np.float32)

        lr_mb_fp16 = ((self.lr_U.size + self.lr_V.size) * 2 + self.lr_res_sparse.nnz * 4) / (1024 * 1024)
        full_mb_fp32 = B.nbytes / (1024 * 1024)
        return {
            "active_items": int(n_act),
            "full_fp32_mb": round(full_mb_fp32, 2),
            "lowrank_plus_sparse_fp16_mb": round(lr_mb_fp16, 2),
            "compression_ratio": round(full_mb_fp32 / max(lr_mb_fp16, 1e-6), 1),
        }


class ALSPlusModel:
    """Weighted GPU ALS++ with degree-scaled regularization, log-confidence, and EmbeddingGemma bridge."""

    def __init__(
        self,
        n_items: int,
        factors: int = 128,
        regularization: float = 0.10,
        deg_reg_power: float = 0.15,
        alpha: float = 18.0,
        log_conf: bool = True,
        iterations: int = 14,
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
        self.item_factors_bridged: Optional[np.ndarray] = None
        self.content_W: Optional[np.ndarray] = None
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

        if content_vecs is not None:
            warm = self.item_deg >= 10
            if not np.any(warm):
                warm = self.item_deg >= 1
            Vw = content_vecs[warm].astype(np.float64)
            Yw = self.item_factors[warm].astype(np.float64)
            wts = np.log1p(self.item_deg[warm].astype(np.float64))
            A_c = (Vw.T * wts[None, :]) @ Vw + np.eye(Vw.shape[1], dtype=np.float64) * content_ridge
            B_c = (Vw.T * wts[None, :]) @ Yw
            self.content_W = np.linalg.solve(A_c, B_c).astype(np.float32)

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


class _MultVAEPlusNet(nn.Module):
    def __init__(self, n_act: int, hidden_dim: int = 512, latent_dim: int = 256, dropout: float = 0.5, tau: float = 0.12):
        super().__init__()
        self.tau = tau
        self.drop = nn.Dropout(dropout)
        self.enc_pos = nn.Linear(n_act, hidden_dim)
        self.enc_neg = nn.Linear(n_act, hidden_dim, bias=False)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.enc_mu = nn.Linear(hidden_dim, latent_dim)
        self.enc_logvar = nn.Linear(hidden_dim, latent_dim)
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
        hp = self.drop(F.normalize(x_pos, p=2, dim=1))
        h = self.enc_pos(hp)
        if x_neg is not None:
            h = h + self.enc_neg(F.normalize(x_neg, p=2, dim=1))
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
    """Dual Pos/Neg Mult-VAE++ with LayerNorm/SiLU, Cosine Decoder, and EmbeddingGemma Bridge."""

    def __init__(
        self,
        n_items: int,
        hidden_dim: int = 512,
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
        self.content_bridge_W: Optional[np.ndarray] = None
        self.cold_item_dec: Optional[np.ndarray] = None
        self.train_time_sec: float = 0.0

    def fit(
        self,
        train_ui_pos: sp.csr_matrix,
        train_ui_neg: Optional[sp.csr_matrix] = None,
        content_vecs: Optional[np.ndarray] = None,
        bridge_ridge: float = 20.0,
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
        Xn = (
            train_ui_neg[valid_u][:, self.active_items].tocsr().astype(np.float32)
            if (self.use_neg_channel and train_ui_neg is not None)
            else None
        )
        n_u = Xp.shape[0]

        dev = torch.device(self.device)
        net = _MultVAEPlusNet(n_act, self.hidden_dim, self.latent_dim, self.dropout, self.tau).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=self.lr * 0.08)

        total_steps = max(1, (n_u // self.batch_size) * self.epochs)
        anneal_steps = int(total_steps * 0.45)
        step = 0

        for _ in range(self.epochs):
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
                kl = -0.5 * torch.sum(
                    1.0 + torch.clamp(logvar, -6.0, 4.0) - mu.pow(2) - torch.clamp(logvar, -6.0, 4.0).exp(), dim=1
                ).mean()
                beta = min(self.anneal_cap, self.anneal_cap * step / max(1, anneal_steps))
                loss = neg_ll + beta * kl
                loss.backward()
                opt.step()
                step += 1
            sched.step()

        net.eval()
        self.net = net

        if content_vecs is not None:
            with torch.no_grad():
                dec_norm = F.normalize(net.item_dec, p=2, dim=1).cpu().numpy().astype(np.float64)
            Vw = content_vecs[self.active_items].astype(np.float64)
            wts = np.log1p(item_nnz[self.active_items].astype(np.float64))
            A_c = (Vw.T * wts[None, :]) @ Vw + np.eye(Vw.shape[1], dtype=np.float64) * bridge_ridge
            B_c = (Vw.T * wts[None, :]) @ dec_norm
            self.content_bridge_W = np.linalg.solve(A_c, B_c).astype(np.float32)
            pred_dec = (content_vecs @ self.content_bridge_W).astype(np.float32)
            pred_dec /= (np.linalg.norm(pred_dec, axis=1, keepdims=True) + 1e-12)
            self.cold_item_dec = pred_dec

        self.train_time_sec = time.perf_counter() - t0
        return self
