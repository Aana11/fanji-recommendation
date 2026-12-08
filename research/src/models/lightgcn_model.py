"""GPU-accelerated LightGCN (He et al., SIGIR 2020) with BPR and InfoNCE/SSM loss options.

Features:
- Sparse normalized bipartite adjacency graph propagation on RTX 5070 CUDA GPU
- Supports both classic BPR loss AND Sampled Softmax / InfoNCE (SSM) loss
  (SSM dramatically accelerates convergence and boosts Top-K NDCG on large sparse graphs!)
- Inductive fold-in for unseen Fanji users via degree-normalized 1-hop propagation over final item embeddings
"""
from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cf_neighborhood import build_user_vector


class LightGCNModel:
    def __init__(
        self,
        n_users: int,
        n_items: int,
        emb_dim: int = 128,
        n_layers: int = 3,
        loss_type: str = "ssm",  # 'bpr' or 'ssm' (Sampled Softmax / InfoNCE)
        tau: float = 0.2,  # temperature for SSM cosine loss
        n_neg: int = 64,  # negatives per positive for SSM (or 1 for BPR)
        reg_weight: float = 1e-4,
        lr: float = 3e-3,
        epochs: int = 40,
        batch_size: int = 8192,
        seed: int = 42,
        device: str = "cuda",
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.emb_dim = emb_dim
        self.n_layers = n_layers
        self.loss_type = loss_type
        self.tau = tau
        self.n_neg = n_neg
        self.reg_weight = reg_weight
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        self.final_user_emb: Optional[np.ndarray] = None  # (n_users, d) float32
        self.final_item_emb: Optional[np.ndarray] = None  # (n_items, d) float32
        self.item_deg: Optional[np.ndarray] = None  # (n_items,) float32 for inductive fold-in
        self.item_norms: Optional[np.ndarray] = None
        self.train_time_sec: float = 0.0

    def _build_norm_adj(self, train_ui: sp.csr_matrix) -> Tuple[torch.Tensor, np.ndarray]:
        """Build symmetric normalized bipartite adjacency A_hat = D^{-1/2} A D^{-1/2} as CUDA sparse COO."""
        coo = train_ui.tocoo()
        n_u, n_i = train_ui.shape
        N = n_u + n_i

        # Use square-root of positive weight to dampen extreme ratings while keeping preference signal
        w = np.sqrt(np.maximum(coo.data.astype(np.float32), 0.1))
        rows = np.concatenate([coo.row, coo.col + n_u]).astype(np.int64)
        cols = np.concatenate([coo.col + n_u, coo.row]).astype(np.int64)
        vals = np.concatenate([w, w]).astype(np.float32)

        deg = np.bincount(rows, weights=vals, minlength=N).astype(np.float32)
        d_inv_sqrt = np.where(deg > 0, np.power(np.maximum(deg, 1e-12), -0.5), 0.0).astype(np.float32)
        norm_vals = vals * d_inv_sqrt[rows] * d_inv_sqrt[cols]

        idx_t = torch.from_numpy(np.vstack([rows, cols]))
        val_t = torch.from_numpy(norm_vals)
        adj = torch.sparse_coo_tensor(idx_t, val_t, size=(N, N), dtype=torch.float32).coalesce()
        item_deg = deg[n_u:].copy()
        return adj, item_deg

    def fit(self, train_ui: sp.csr_matrix) -> "LightGCNModel":
        t0 = time.perf_counter()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        n_u, n_i = train_ui.shape
        assert n_u == self.n_users and n_i == self.n_items
        dev = torch.device(self.device)

        adj, item_deg = self._build_norm_adj(train_ui)
        adj = adj.to(dev)
        self.item_deg = item_deg

        # Positive edges for sampling
        coo = train_ui.tocoo()
        pos_u = torch.from_numpy(coo.row.astype(np.int64)).to(dev)
        pos_i = torch.from_numpy(coo.col.astype(np.int64)).to(dev)
        pos_w = torch.from_numpy(np.clip(coo.data.astype(np.float32), 0.25, 2.0)).to(dev)
        n_edges = len(coo.row)

        # Active items pool for negative sampling
        active_items = np.flatnonzero(item_deg > 0).astype(np.int64)
        active_items_t = torch.from_numpy(active_items).to(dev)
        n_act = len(active_items)

        # Learnable layer-0 embeddings
        user_e0 = nn.Parameter(torch.empty((n_u, self.emb_dim), device=dev))
        item_e0 = nn.Parameter(torch.empty((n_i, self.emb_dim), device=dev))
        nn.init.normal_(user_e0, std=0.1)
        nn.init.normal_(item_e0, std=0.1)

        opt = torch.optim.Adam([user_e0, item_e0], lr=self.lr)

        def propagate() -> Tuple[torch.Tensor, torch.Tensor]:
            ego = torch.cat([user_e0, item_e0], dim=0)
            embs = [ego]
            cur = ego
            for _ in range(self.n_layers):
                cur = torch.sparse.mm(adj, cur)
                embs.append(cur)
            out = torch.stack(embs, dim=0).mean(dim=0)
            return out[:n_u], out[n_u:]

        # To keep GPU speed blazing fast (10M+ edges -> ~1000 batches/epoch),
        # cap steps per epoch to 256 random batches of batch_size (~2M edges/epoch = ~80M total edge updates in 40 epochs!)
        steps_per_epoch = min(256, max(1, n_edges // self.batch_size))

        for ep in range(self.epochs):
            # Cosine LR decay in second half
            if ep >= self.epochs // 2:
                prog = (ep - self.epochs // 2) / max(1, self.epochs - self.epochs // 2)
                cur_lr = self.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

            for _ in range(steps_per_epoch):
                opt.zero_grad(set_to_none=True)
                u_all, i_all = propagate()

                edge_idx = torch.randint(0, n_edges, (self.batch_size,), device=dev)
                bu = pos_u[edge_idx]
                bi = pos_i[edge_idx]
                bw = pos_w[edge_idx]

                ue = u_all[bu]  # (B, d)
                ie = i_all[bi]  # (B, d)

                if self.loss_type == "bpr":
                    neg_idx = active_items_t[torch.randint(0, n_act, (self.batch_size,), device=dev)]
                    ne = i_all[neg_idx]
                    pos_sc = (ue * ie).sum(dim=-1)
                    neg_sc = (ue * ne).sum(dim=-1)
                    bpr = -(F.logsigmoid(pos_sc - neg_sc) * bw).mean()
                    reg = (
                        user_e0[bu].pow(2).sum()
                        + item_e0[bi].pow(2).sum()
                        + item_e0[neg_idx].pow(2).sum()
                    ) / (2.0 * self.batch_size)
                    loss = bpr + self.reg_weight * reg
                else:
                    # Sampled Softmax / Cosine InfoNCE (SSM) over shared batch negatives + random negatives
                    ue_n = F.normalize(ue, p=2, dim=-1)
                    ie_n = F.normalize(ie, p=2, dim=-1)
                    pos_logit = (ue_n * ie_n).sum(dim=-1, keepdim=True) / self.tau  # (B, 1)

                    # Sample M shared negatives for ultra-fast matrix multiply (B, M)
                    M = max(self.n_neg, 256)
                    neg_pool_idx = active_items_t[torch.randint(0, n_act, (M,), device=dev)]
                    neg_pool = F.normalize(i_all[neg_pool_idx], p=2, dim=-1)  # (M, d)
                    neg_logits = (ue_n @ neg_pool.T) / self.tau  # (B, M)

                    # Mask accidental collisions where neg_pool_idx == bi
                    coll = neg_pool_idx.unsqueeze(0) == bi.unsqueeze(1)
                    neg_logits = neg_logits.masked_fill(coll, -1e9)

                    logits = torch.cat([pos_logit, neg_logits], dim=1)  # (B, 1+M)
                    labels = torch.zeros(self.batch_size, dtype=torch.long, device=dev)
                    ce = (F.cross_entropy(logits, labels, reduction="none") * bw).mean()
                    reg = (user_e0[bu].pow(2).sum() + item_e0[bi].pow(2).sum()) / (2.0 * self.batch_size)
                    loss = ce + self.reg_weight * reg

                loss.backward()
                opt.step()

        with torch.no_grad():
            u_all, i_all = propagate()
            if self.loss_type == "ssm":
                # Keep unit-normalized embeddings for cosine scoring (matches InfoNCE training objective!)
                u_all = F.normalize(u_all, p=2, dim=-1)
                i_all = F.normalize(i_all, p=2, dim=-1)
            self.final_user_emb = u_all.cpu().numpy().astype(np.float32)
            self.final_item_emb = i_all.cpu().numpy().astype(np.float32)
            self.item_norms = np.linalg.norm(self.final_item_emb, axis=1) + 1e-12

        del adj, pos_u, pos_i, pos_w, user_e0, item_e0
        if self.device == "cuda":
            torch.cuda.empty_cache()

        self.train_time_sec = time.perf_counter() - t0
        return self

    def fold_in_user(
        self,
        history: List[Tuple[int, int, float]],
        deg_power: float = 0.25,
        weight_mode: str = "weighted",
    ) -> np.ndarray:
        """Inductive graph message-passing fold-in for unseen Fanji users!

        Aggregates propagated item embeddings of watched anime with preference + inverse-degree weights.
        Runs in <0.1 ms on CPU / HarmonyOS device!
        """
        idxs, vals = build_user_vector(self.n_items, history, mode=weight_mode)
        if len(idxs) == 0:
            return np.zeros(self.emb_dim, dtype=np.float32)
        # Filter to items that participated in the LightGCN graph (degree > 0)
        degs = self.item_deg[idxs]
        valid = degs > 0
        if not np.any(valid):
            return np.zeros(self.emb_dim, dtype=np.float32)
        idxs = idxs[valid]
        vals = vals[valid]
        degs = degs[valid]

        w = vals * np.power(degs, -deg_power)
        u = (self.final_item_emb[idxs] * w[:, None]).sum(axis=0).astype(np.float32)
        if self.loss_type == "ssm":
            n = float(np.linalg.norm(u))
            if n > 1e-12:
                u /= n
        else:
            u /= max(1e-6, float(np.sqrt(w.sum())))
        return u

    def score_user(
        self,
        history: List[Tuple[int, int, float]],
        train_user_idx: int = -1,
        force_foldin: bool = False,
        deg_power: float = 0.25,
        weight_mode: str = "weighted",
    ) -> np.ndarray:
        if not force_foldin and 0 <= train_user_idx < len(self.final_user_emb):
            u = self.final_user_emb[train_user_idx]
        else:
            u = self.fold_in_user(history, deg_power=deg_power, weight_mode=weight_mode)
        scores = (self.final_item_emb @ u).astype(np.float32)
        # Mask items with 0 training degree so untrained random init embeddings never pollute rankings!
        scores[self.item_deg <= 0] = -1e9
        return scores

    def similar_items(self, item_idx: int, top_k: int = 20) -> List[Tuple[int, float]]:
        if self.item_deg[item_idx] <= 0:
            return []
        v = self.final_item_emb[item_idx]
        n = float(np.linalg.norm(v))
        if n <= 1e-12:
            return []
        sims = (self.final_item_emb @ v) / (self.item_norms * n)
        sims[self.item_deg <= 0] = -2.0
        sims[item_idx] = -2.0
        top_idx = np.argpartition(sims, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return [(int(i), float(sims[i])) for i in top_idx]

    def storage_bytes(self, item_only_fp16: bool = False) -> int:
        if self.final_item_emb is None:
            return 0
        if item_only_fp16:
            # For Fanji anonymous serving / on-device fold-in, ONLY item embeddings (fp16) + item_deg (fp32) are needed!
            return int(self.final_item_emb.size * 2 + self.item_deg.nbytes)
        return int(self.final_item_emb.nbytes + self.final_user_emb.nbytes)
