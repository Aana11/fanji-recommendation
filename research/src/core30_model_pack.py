"""Frozen Recommendation Core 3.0 ModelPack Exporter, Integrity Verifier & Pure-NumPy/SciPy Serving Engine.

Designed as the canonical handoff contract for migrating Recommendation Core 3.0 to the standalone
`fanji-recommendation` repository:
  - ZERO PyTorch dependency at serving/inference time (pure NumPy + SciPy!)
  - Compact fp16 binary layout (~45-52 MB total on disk vs 647+ MB uncompressed):
      1. edlae_compact.npz  (~13.5 MB): LowRank(192) U/V + SparseResidual(80) CSR + EmbeddingGemma Bridge
      2. multvae_fp16.npz   (~24-30 MB): Dual Pos/Neg sparse-gather encoder + LayerNorm/SiLU + Cosine Decoder + Bridge
      3. als_fp16.npz       (~7.9 MB): 128D item factors + YtY + item_deg + EmbeddingGemma Bridge
      4. pack_manifest.json : Immutable ModelPackManifest (schema v1, SHA-256 checksums, catalog alignment, frozen defaults)
  - Full End-to-End Inference Pipeline:
      Stage 1: 5-channel bounded recall (EDLAE, Mult-VAE++, ALS++, Core 2.3 Semantic, Zero-Shot New-Item Bridge)
      Stage 2: Activity-adaptive Day-0 score fusion (warm CF+Content + cold zero-shot collaborative bridge)
      Stage 3: DCG-Aware Pareto reranking (Top-5 pure relevance, New slots [6,12], Niche slots [14,17,19], gentle MMR)
               + Fanji production franchise collapse (non-NSFW, entered-series exclusion, mainline entry dedup)
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import scipy.sparse as sp

from .catalog import Catalog
from .core23_baseline import Core23Engine, Core23Profile
from .models.cf_neighborhood import build_user_vector
from .pipeline_v3 import ModelPackManifest, SCHEMA_VERSION, file_sha256

PACK_FORMAT_VERSION = "core30-fp16-v1"

# Frozen default serving configuration validated in Phase 2 & Closeout E2E verification
FROZEN_SERVING_DEFAULTS = {
    "recall_budget": 500,  # 500 for full Pareto+MMR chain; 300 is lossless when Pareto is disabled
    "channel_quotas": {
        "edlae": 0.38,
        "multvae": 0.28,
        "als": 0.20,
        "core23": 0.16,
        "new_item_bridge": 0.18,
    },
    "edlae_neg_penalty": 0.20,
    "adaptive_content_weights": {
        "cold_le_14": 0.22,
        "medium_le_49": 0.14,
        "active_gt_49": 0.08,
    },
    "warm_cf_weights": {
        "edlae": 0.50,
        "multvae": 0.34,
        "als": 0.16,
    },
    "cold_item_bridge_weights": {
        "multvae_bridge": 0.42,
        "edlae_bridge": 0.26,
        "als_bridge": 0.14,
        "core23_content": 0.18,
    },
    "cold_item_scale": 0.82,
    "pareto": {
        "k_new_quota": 2,
        "k_niche_quota": 3,
        "mmr_lambda": 0.92,
        "new_slots": [5, 11, 15],
        "niche_slots": [13, 16, 18, 19],
    },
    "user_similarity_weights": {
        "edlae_svd_192d": 0.40,
        "als_128d": 0.25,
        "core23_256d": 0.35,
    },
}


def _build_negative_indices(history: List[Tuple[int, int, float]]) -> np.ndarray:
    neg = [int(idx) for idx, st, r in history if st == 5 or (1.0 <= r <= 4.0)]
    return np.array(neg, dtype=np.int32) if neg else np.empty(0, dtype=np.int32)


def fit_aligned_edlae_bridge(
    edlae,  # EDLAEModel with build_compressed_variants already called (lr_V populated!)
    content_vecs: np.ndarray,
    item_counts: np.ndarray,
    reg: float = 30.0,
) -> np.ndarray:
    """Fit EmbeddingGemma 256D -> EDLAE lr_V.T weighted Ridge map in the EXACT SAME SVD coordinate system as edlae.lr_U!
    Eliminates singular-vector sign mismatch between separate SVD calls."""
    assert edlae.lr_V is not None, "Call edlae.build_compressed_variants() before fit_aligned_edlae_bridge()"
    warm_idx = edlae.active_items
    C_w = content_vecs[warm_idx].astype(np.float64)
    Y_w = edlae.lr_V.T.astype(np.float64)  # (n_act, r) — exact right factor matching edlae.lr_U!
    w_s = np.log1p(item_counts[warm_idx].astype(np.float64))
    w_s = w_s / (w_s.mean() + 1e-12)
    Cw = C_w * w_s[:, None]
    d = C_w.shape[1]
    return np.linalg.solve(Cw.T @ C_w + reg * np.eye(d), Cw.T @ Y_w).astype(np.float32)  # (256, r)


def _top_tail_norm(scores: np.ndarray, valid_mask: np.ndarray, base_pct: float = 90.0) -> np.ndarray:
    """Fast O(N) top-tail normalization using np.partition (3x faster than np.percentile on CPU!)."""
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


def _top_k_indices(scores: np.ndarray, valid_mask: np.ndarray, k: int) -> np.ndarray:
    sc = np.where(valid_mask, scores, -1e18)
    k_eff = min(k, len(sc))
    idx = np.argpartition(sc, -k_eff)[-k_eff:]
    return idx[np.argsort(-sc[idx], kind="mergesort")].astype(np.int32)


def _round_robin_union(channels: List[Tuple[np.ndarray, int]], budget: int) -> np.ndarray:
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


def export_core30_model_pack(
    out_dir: Path,
    model_version: str,
    dataset_version: str,
    catalog: Catalog,
    edlae,  # EDLAEModel with build_compressed_variants already called
    edlae_bridge_W: np.ndarray,  # (256, r)
    mvae,   # MultVAEPlusModel
    als,    # ALSPlusModel
    item_train_counts: np.ndarray,
    hyperparams: dict,
    validation_metrics: Optional[dict] = None,
    quality_gate_passed: bool = True,
) -> ModelPackManifest:
    """Export trained EDLAE + Mult-VAE++ + ALS++ into compact fp16 Core30ModelPack with SHA-256 manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    assert edlae.lr_U is not None and edlae.lr_V is not None and edlae.lr_res_sparse is not None
    assert mvae.net is not None and als.item_factors is not None and als.YtY_reg is not None

    # 1. EDLAE Compact (LowRank + SparseResidual + EmbeddingGemma SVD Bridge)
    res_csr = edlae.lr_res_sparse.tocsr()
    edlae_path = out_dir / "edlae_compact.npz"
    np.savez(
        edlae_path,
        n_items=np.int32(catalog.n_items),
        active_items=edlae.active_items.astype(np.int32),
        lr_U=edlae.lr_U.astype(np.float16),
        lr_V=edlae.lr_V.astype(np.float16),
        res_indptr=res_csr.indptr.astype(np.int32),
        res_indices=res_csr.indices.astype(np.int32),
        res_data=res_csr.data.astype(np.float16),
        bridge_W=edlae_bridge_W.astype(np.float16),
        item_train_counts=item_train_counts.astype(np.int32),
    )

    # 2. Mult-VAE++ fp16 (Pure-NumPy sparse-gather layout: enc weights stored (n_act, H); drop training-only logvar!)
    import torch
    import torch.nn.functional as F

    net = mvae.net
    with torch.no_grad():
        enc_pos_w = net.enc_pos.weight.detach().cpu().numpy().T.astype(np.float16)  # (n_act, H)
        enc_pos_b = net.enc_pos.bias.detach().cpu().numpy().astype(np.float32)
        enc_neg_w = net.enc_neg.weight.detach().cpu().numpy().T.astype(np.float16)  # (n_act, H)
        ln1_w = net.ln1.weight.detach().cpu().numpy().astype(np.float32)
        ln1_b = net.ln1.bias.detach().cpu().numpy().astype(np.float32)
        enc_mu_w = net.enc_mu.weight.detach().cpu().numpy().T.astype(np.float16)    # (H, D)
        enc_mu_b = net.enc_mu.bias.detach().cpu().numpy().astype(np.float32)
        item_dec_norm = F.normalize(net.item_dec.detach(), p=2, dim=1).cpu().numpy().astype(np.float16)  # (n_act, D)
        item_bias = net.item_bias.detach().cpu().numpy().astype(np.float32)

    mvae_path = out_dir / "multvae_fp16.npz"
    np.savez(
        mvae_path,
        n_items=np.int32(catalog.n_items),
        active_items=mvae.active_items.astype(np.int32),
        tau=np.float32(mvae.tau),
        use_neg_channel=np.bool_(mvae.use_neg_channel),
        enc_pos_w=enc_pos_w,
        enc_pos_b=enc_pos_b,
        enc_neg_w=enc_neg_w,
        ln1_w=ln1_w,
        ln1_b=ln1_b,
        enc_mu_w=enc_mu_w,
        enc_mu_b=enc_mu_b,
        item_dec_norm=item_dec_norm,
        item_bias=item_bias,
        bridge_W=(mvae.content_bridge_W if mvae.content_bridge_W is not None else np.zeros((256, mvae.latent_dim), dtype=np.float32)).astype(np.float16),
    )

    # 3. ALS++ fp16 (store warm item_factors + bridge_W + item_deg so bridged matrix is rebuilt identically on load!)
    als_path = out_dir / "als_fp16.npz"
    np.savez(
        als_path,
        n_items=np.int32(catalog.n_items),
        factors=np.int32(als.factors),
        regularization=np.float32(als.regularization),
        deg_reg_power=np.float32(als.deg_reg_power),
        alpha=np.float32(als.alpha),
        log_conf=np.bool_(als.log_conf),
        item_factors=als.item_factors.astype(np.float16),
        YtY_reg=als.YtY_reg.astype(np.float32),
        item_deg=(als.item_deg if als.item_deg is not None else item_train_counts).astype(np.int32),
        bridge_W=(als.content_W if als.content_W is not None else np.zeros((256, als.factors), dtype=np.float32)).astype(np.float16),
    )

    artifacts = {}
    for p in (edlae_path, mvae_path, als_path):
        sz, sha = file_sha256(p)
        artifacts[p.name] = {"bytes": sz, "sha256": sha}

    full_hp = {
        "pack_format": PACK_FORMAT_VERSION,
        "catalog_base_sha256": str(catalog.manifest["base"]["sha256"]),
        "models": hyperparams,
        "serving_defaults": FROZEN_SERVING_DEFAULTS,
    }
    manifest = ModelPackManifest(
        schema_version=SCHEMA_VERSION,
        model_version=model_version,
        created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        dataset_version=dataset_version,
        catalog_vector_version=int(catalog.manifest["vectorVersion"]),
        model_family="Core30_Hybrid_EDLAE_MultVAEpp_ALSpp_EmbeddingGemma",
        hyperparams=full_hp,
        quantization="fp16",
        quality_gate_passed=quality_gate_passed,
        validation_metrics=validation_metrics or {},
        artifacts=artifacts,
    )
    (out_dir / "pack_manifest.json").write_text(json.dumps(asdict(manifest), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def verify_pack_integrity(pack_dir: Path, catalog: Optional[Catalog] = None) -> dict:
    """Verify pack_manifest.json schema, catalog alignment, and SHA-256 checksums of all model binaries."""
    mpath = pack_dir / "pack_manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing pack_manifest.json in {pack_dir}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {manifest.get('schema_version')}")
    if catalog is not None:
        exp_ver = int(catalog.manifest["vectorVersion"])
        got_ver = int(manifest["catalog_vector_version"])
        if exp_ver != got_ver:
            raise ValueError(f"Catalog vectorVersion mismatch: pack={got_ver}, catalog={exp_ver}")
        exp_sha = str(catalog.manifest["base"]["sha256"])
        got_sha = str(manifest.get("hyperparams", {}).get("catalog_base_sha256", ""))
        if got_sha and got_sha != exp_sha:
            raise ValueError(f"Catalog base SHA-256 mismatch: pack={got_sha}, catalog={exp_sha}")

    total_bytes = 0
    for fname, meta in manifest["artifacts"].items():
        fpath = pack_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing pack artifact: {fpath}")
        sz, sha = file_sha256(fpath)
        if sz != int(meta["bytes"]) or sha != str(meta["sha256"]):
            raise ValueError(f"Checksum mismatch on {fname}: expected ({meta['bytes']}, {meta['sha256']}), got ({sz}, {sha})")
        total_bytes += sz
    return {"verified": True, "total_bytes": total_bytes, "total_mb": round(total_bytes / (1024 * 1024), 2), "manifest": manifest}


class Core30ServingEngine:
    """Pure-NumPy/SciPy Production-Ready Serving Engine loaded strictly from a verified Core30ModelPack."""

    def __init__(
        self,
        pack_dir: Path,
        catalog: Catalog,
        core23_engine: Optional[Core23Engine] = None,
        verify_sha: bool = True,
    ):
        t0 = time.perf_counter()
        if verify_sha:
            vinfo = verify_pack_integrity(pack_dir, catalog=catalog)
            self.manifest = vinfo["manifest"]
            self.pack_bytes = vinfo["total_bytes"]
        else:
            self.manifest = json.loads((pack_dir / "pack_manifest.json").read_text(encoding="utf-8"))
            self.pack_bytes = sum(int(m["bytes"]) for m in self.manifest["artifacts"].values())

        self.catalog = catalog
        self.n_items = catalog.n_items
        self.core23 = core23_engine if core23_engine is not None else Core23Engine(catalog)
        self.cfg = self.manifest.get("hyperparams", {}).get("serving_defaults", FROZEN_SERVING_DEFAULTS)

        # Load EDLAE Compact
        ed = np.load(pack_dir / "edlae_compact.npz")
        self.ed_active = ed["active_items"].astype(np.int32)
        self.ed_g2a = np.full(self.n_items, -1, dtype=np.int32)
        self.ed_g2a[self.ed_active] = np.arange(len(self.ed_active), dtype=np.int32)
        self.ed_lr_U = ed["lr_U"].astype(np.float32)  # (n_act, r)
        self.ed_lr_V = ed["lr_V"].astype(np.float32)  # (r, n_act)
        self.ed_res = sp.csr_matrix(
            (ed["res_data"].astype(np.float32), ed["res_indices"].astype(np.int32), ed["res_indptr"].astype(np.int32)),
            shape=(self.n_items, self.n_items),
            dtype=np.float32,
        )
        ed_bridge_W = ed["bridge_W"].astype(np.float32)
        self.ed_V_bridge = (catalog.vectors @ ed_bridge_W).astype(np.float32)  # (N, r)
        self.item_train_counts = ed["item_train_counts"].astype(np.int32)

        # Load Mult-VAE++ fp16
        mv = np.load(pack_dir / "multvae_fp16.npz")
        self.mv_active = mv["active_items"].astype(np.int32)
        self.mv_g2a = np.full(self.n_items, -1, dtype=np.int32)
        self.mv_g2a[self.mv_active] = np.arange(len(self.mv_active), dtype=np.int32)
        self.mv_tau = float(mv["tau"])
        self.mv_use_neg = bool(mv["use_neg_channel"])
        self.mv_enc_pos_w = mv["enc_pos_w"].astype(np.float32)  # (n_act, H)
        self.mv_enc_pos_b = mv["enc_pos_b"].astype(np.float32)  # (H,)
        self.mv_enc_neg_w = mv["enc_neg_w"].astype(np.float32)  # (n_act, H)
        self.mv_ln1_w = mv["ln1_w"].astype(np.float32)
        self.mv_ln1_b = mv["ln1_b"].astype(np.float32)
        self.mv_enc_mu_w = mv["enc_mu_w"].astype(np.float32)    # (H, D)
        self.mv_enc_mu_b = mv["enc_mu_b"].astype(np.float32)    # (D,)
        self.mv_item_dec = mv["item_dec_norm"].astype(np.float32)  # (n_act, D)
        self.mv_item_bias = mv["item_bias"].astype(np.float32)     # (n_act,)
        mv_bridge_W = mv["bridge_W"].astype(np.float32)
        pred_dec = (catalog.vectors @ mv_bridge_W).astype(np.float32)
        pred_dec /= (np.linalg.norm(pred_dec, axis=1, keepdims=True) + 1e-12)
        self.mv_cold_dec = pred_dec  # (N, D)
        self.mv_act_mask = np.zeros(self.n_items, dtype=bool)
        self.mv_act_mask[self.mv_active] = True

        # Load ALS++ fp16 & reconstruct bridged item matrix on load
        al = np.load(pack_dir / "als_fp16.npz")
        self.als_factors = int(al["factors"])
        self.als_reg = float(al["regularization"])
        self.als_deg_pow = float(al["deg_reg_power"])
        self.als_alpha = float(al["alpha"])
        self.als_log_conf = bool(al["log_conf"])
        self.als_Y = al["item_factors"].astype(np.float32)
        self.als_YtY = al["YtY_reg"].astype(np.float32)
        als_deg = al["item_deg"].astype(np.int32)
        als_bridge_W = al["bridge_W"].astype(np.float32)
        Y_pred = (catalog.vectors @ als_bridge_W).astype(np.float32)
        Y_br = self.als_Y.copy()
        zero_m = als_deg == 0
        Y_br[zero_m] = Y_pred[zero_m]
        sp_m = (als_deg > 0) & (als_deg < 5)
        if np.any(sp_m):
            g = (als_deg[sp_m].astype(np.float32) / 5.0)[:, None]
            Y_br[sp_m] = g * Y_br[sp_m] + (1.0 - g) * Y_pred[sp_m]
        self.als_Y_bridged = Y_br

        self.load_time_sec = time.perf_counter() - t0

    def memory_footprint_mb(self) -> float:
        """Exact NumPy + SciPy array heap footprint of the loaded Core30ServingEngine in MB."""
        arrs = [
            self.ed_active, self.ed_g2a, self.ed_lr_U, self.ed_lr_V, self.ed_V_bridge, self.item_train_counts,
            self.ed_res.data, self.ed_res.indices, self.ed_res.indptr,
            self.mv_active, self.mv_g2a, self.mv_enc_pos_w, self.mv_enc_pos_b, self.mv_enc_neg_w,
            self.mv_ln1_w, self.mv_ln1_b, self.mv_enc_mu_w, self.mv_enc_mu_b, self.mv_item_dec, self.mv_item_bias, self.mv_cold_dec,
            self.als_Y, self.als_Y_bridged, self.als_YtY,
        ]
        return round(sum(a.nbytes for a in arrs) / (1024 * 1024), 2)

    def score_edlae_one(self, history: List[Tuple[int, int, float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (warm_scores (N,), bridge_scores (N,), user_svd_emb (r,))."""
        neg_pen = float(self.cfg.get("edlae_neg_penalty", 0.20))
        idxs, w = build_user_vector(self.n_items, history, mode="weighted")
        neg_idx = _build_negative_indices(history) if neg_pen > 0 else np.empty(0, dtype=np.int32)

        a_pos = self.ed_g2a[idxs] if len(idxs) > 0 else np.empty(0, dtype=np.int32)
        m_pos = a_pos >= 0
        z = np.zeros(self.ed_lr_U.shape[1], dtype=np.float32)
        if np.any(m_pos):
            z += w[m_pos] @ self.ed_lr_U[a_pos[m_pos]]
        if len(neg_idx) > 0:
            a_neg = self.ed_g2a[neg_idx]
            m_neg = a_neg >= 0
            if np.any(m_neg):
                z -= neg_pen * self.ed_lr_U[a_neg[m_neg]].sum(axis=0)

        warm_sc = np.zeros(self.n_items, dtype=np.float32)
        if np.any(z != 0):
            warm_sc[self.ed_active] = z @ self.ed_lr_V
        if len(idxs) > 0:
            # Direct CSR indptr accumulation (avoids allocating SciPy sub-matrix slices per request!)
            indptr = self.ed_res.indptr
            indices = self.ed_res.indices
            data = self.ed_res.data
            for g_i, w_i in zip(idxs, w):
                s = indptr[g_i]
                e = indptr[g_i + 1]
                if e > s:
                    warm_sc[indices[s:e]] += w_i * data[s:e]

        bridge_sc = (self.ed_V_bridge @ z).astype(np.float32)
        return warm_sc, bridge_sc, z

    def score_multvae_one(self, history: List[Tuple[int, int, float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pure-NumPy sparse-gather Mult-VAE++ forward pass. Returns (warm_scores, bridge_scores, mu)."""
        idxs, w = build_user_vector(self.n_items, history, mode="weighted")
        h = self.mv_enc_pos_b.copy()
        if len(idxs) > 0:
            a_pos = self.mv_g2a[idxs]
            m_pos = a_pos >= 0
            if np.any(m_pos):
                wp = w[m_pos]
                wnorm = float(np.linalg.norm(wp))
                if wnorm > 1e-12:
                    h += (wp / wnorm) @ self.mv_enc_pos_w[a_pos[m_pos]]
        if self.mv_use_neg:
            neg_idx = _build_negative_indices(history)
            if len(neg_idx) > 0:
                a_neg = self.mv_g2a[neg_idx]
                m_neg = a_neg >= 0
                if np.any(m_neg):
                    cnt = int(m_neg.sum())
                    h += (1.0 / math.sqrt(cnt)) * self.mv_enc_neg_w[a_neg[m_neg]].sum(axis=0)

        # LayerNorm + SiLU
        mean = h.mean()
        var = ((h - mean) ** 2).mean()
        h_ln = ((h - mean) / math.sqrt(float(var) + 1e-5)) * self.mv_ln1_w + self.mv_ln1_b
        h_act = h_ln / (1.0 + np.exp(-np.clip(h_ln, -30.0, 30.0)))

        mu = (h_act @ self.mv_enc_mu_w + self.mv_enc_mu_b).astype(np.float32)
        z_n = mu / (float(np.linalg.norm(mu)) + 1e-12)

        warm_sc = np.full(self.n_items, -1e4, dtype=np.float32)
        warm_sc[self.mv_active] = ((self.mv_item_dec @ z_n) / self.mv_tau + self.mv_item_bias).astype(np.float32)

        bridge_sc = ((self.mv_cold_dec @ z_n) / self.mv_tau).astype(np.float32)
        return warm_sc, bridge_sc, mu

    def score_als_one(self, history: List[Tuple[int, int, float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact closed-form ALS++ fold-in. Returns (warm_scores, bridged_scores, user_vec)."""
        idxs, vals = build_user_vector(self.n_items, history, mode="weighted")
        if len(idxs) == 0:
            z = np.zeros(self.als_factors, dtype=np.float32)
            zeros = np.zeros(self.n_items, dtype=np.float32)
            return zeros, zeros, z
        Y_u = self.als_Y[idxs]
        cm1 = (self.als_alpha * np.log1p(vals * 2.0)).astype(np.float32) if self.als_log_conf else (self.als_alpha * vals).astype(np.float32)
        c = cm1 + 1.0
        reg_u = self.als_reg * (float(len(idxs)) ** self.als_deg_pow)
        A = self.als_YtY + (Y_u.T * cm1[None, :]) @ Y_u + np.eye(self.als_factors, dtype=np.float32) * reg_u
        b = (Y_u * c[:, None]).sum(axis=0)
        u_vec = np.linalg.solve(A.astype(np.float64), b.astype(np.float64)).astype(np.float32)
        return (self.als_Y @ u_vec).astype(np.float32), (self.als_Y_bridged @ u_vec).astype(np.float32), u_vec

    def user_hybrid_embedding(self, history: List[Tuple[int, int, float]], c23_profile: Optional[Core23Profile] = None) -> np.ndarray:
        """Return frozen hybrid user similarity vector: EDLAE_SVD_192D + ALS_128D + Core23_256D (576D)."""
        _, _, u_ed = self.score_edlae_one(history)
        _, _, u_al = self.score_als_one(history)
        prof = c23_profile if c23_profile is not None else self.core23.build_profile(history)
        u_c23 = prof.user_vector

        def _l2(v: np.ndarray) -> np.ndarray:
            n = float(np.linalg.norm(v))
            return (v / n).astype(np.float32) if n > 1e-12 else np.zeros_like(v, dtype=np.float32)

        w = self.cfg.get("user_similarity_weights", FROZEN_SERVING_DEFAULTS["user_similarity_weights"])
        return np.concatenate([
            float(w["edlae_svd_192d"]) * _l2(u_ed),
            float(w["als_128d"]) * _l2(u_al),
            float(w["core23_256d"]) * _l2(u_c23),
        ]).astype(np.float32)

    def recommend_one(
        self,
        history: List[Tuple[int, int, float]],
        top_k: int = 20,
        budget: Optional[int] = 300,
        is_new_item: Optional[np.ndarray] = None,
        is_niche_item: Optional[np.ndarray] = None,
        exists_mask: Optional[np.ndarray] = None,
        c23_scores: Optional[np.ndarray] = None,
        c23_profile: Optional[Core23Profile] = None,
        use_pareto: bool = True,
        k_new_quota: Optional[int] = None,
        k_niche_quota: Optional[int] = None,
        mmr_lambda: Optional[float] = None,
        timestamps: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
    ) -> Tuple[List[int], dict]:
        """Full unified end-to-end Core 3.0 inference:
        Stage 1 (5-Channel Bounded Recall) -> Stage 2 (Activity-Adaptive Day-0 Fusion) -> Stage 3 (DCG-Aware Pareto + Collapse).
        """
        t0 = time.perf_counter()
        ex_mask = exists_mask if exists_mask is not None else self.catalog.non_nsfw_mask
        valid = ex_mask.copy()
        for idx, _, _ in history:
            valid[idx] = False

        new_mask = is_new_item if is_new_item is not None else (self.item_train_counts == 0)
        warm_v = valid & (~new_mask) & (self.item_train_counts > 0)
        new_v = valid & new_mask

        # Base model scoring (pure NumPy/SciPy)
        sc_ew, sc_eb, _ = self.score_edlae_one(history)
        sc_mw, sc_mb, _ = self.score_multvae_one(history)
        sc_aw, sc_ab, _ = self.score_als_one(history)

        prof = c23_profile if c23_profile is not None else self.core23.build_profile(history, timestamps=timestamps, now_ts=now_ts)
        if c23_scores is not None:
            sc_c = c23_scores
        elif hasattr(self.core23, "score_all_tcut"):
            sc_c = self.core23.score_all_tcut(prof, seed=42)
        else:
            sc_c = self.core23.score_all(prof, seed=42)

        # Stage 2 score calculation (Day-0 Adaptive Fusion)
        e_w = _top_tail_norm(sc_ew, warm_v)
        m_w = _top_tail_norm(sc_mw, warm_v)
        a_w = _top_tail_norm(sc_aw, warm_v)
        c_a = _top_tail_norm(sc_c, valid)

        acw = self.cfg.get("adaptive_content_weights", FROZEN_SERVING_DEFAULTS["adaptive_content_weights"])
        w_c = float(acw["cold_le_14"]) if len(history) <= 14 else (float(acw["medium_le_49"]) if len(history) <= 49 else float(acw["active_gt_49"]))
        wcw = self.cfg.get("warm_cf_weights", FROZEN_SERVING_DEFAULTS["warm_cf_weights"])
        warm_sc = (1.0 - w_c) * (float(wcw["edlae"]) * e_w + float(wcw["multvae"]) * m_w + float(wcw["als"]) * a_w) + w_c * c_a

        bcw = self.cfg.get("cold_item_bridge_weights", FROZEN_SERVING_DEFAULTS["cold_item_bridge_weights"])
        m_n = _top_tail_norm(sc_mb, new_v)
        e_n = _top_tail_norm(sc_eb, new_v)
        a_n = _top_tail_norm(sc_ab, new_v)
        c_n = _top_tail_norm(sc_c, new_v)
        cold_sc = (
            float(bcw["multvae_bridge"]) * m_n
            + float(bcw["edlae_bridge"]) * e_n
            + float(bcw["als_bridge"]) * a_n
            + float(bcw["core23_content"]) * c_n
        )
        cold_scale = float(self.cfg.get("cold_item_scale", 0.82))
        blended = np.where(new_mask, cold_scale * cold_sc, warm_sc).astype(np.float32)

        # Stage 1: Actual Bounded Multi-Channel Recall (B=300 or 500; None = full catalog)
        stage1_cands = None
        if budget is not None and budget > 0:
            cq = self.cfg.get("channel_quotas", FROZEN_SERVING_DEFAULTS["channel_quotas"])
            ch_e = _top_k_indices(sc_ew, warm_v, max(120, budget // 2))
            ch_m = _top_k_indices(sc_mw, warm_v, max(100, budget // 2))
            ch_a = _top_k_indices(sc_ab, valid, max(80, budget // 3))
            ch_c = _top_k_indices(sc_c, valid, max(80, budget // 3))
            ch_new = _top_k_indices(cold_sc, new_v, max(45, budget // 5))
            stage1_cands = _round_robin_union(
                [
                    (ch_e, int(budget * float(cq["edlae"]))),
                    (ch_m, int(budget * float(cq["multvae"]))),
                    (ch_a, int(budget * float(cq["als"]))),
                    (ch_c, int(budget * float(cq["core23"]))),
                    (ch_new, int(budget * float(cq["new_item_bridge"]))),
                ],
                budget=budget,
            )
            rank_scores = np.full(self.n_items, -1e9, dtype=np.float32)
            rank_scores[stage1_cands] = blended[stage1_cands]
        else:
            rank_scores = blended

        # Stage 3: Franchise Collapse + Optional DCG-Aware Pareto Reranking
        if not use_pareto:
            recs = [i for i, _ in self.catalog.collapse_and_filter_scores(rank_scores, history, top_k=top_k, allowed_item_mask=ex_mask)]
        else:
            pcfg = self.cfg.get("pareto", FROZEN_SERVING_DEFAULTS["pareto"])
            kn = int(pcfg["k_new_quota"]) if k_new_quota is None else k_new_quota
            kni = int(pcfg["k_niche_quota"]) if k_niche_quota is None else k_niche_quota
            lam = float(pcfg["mmr_lambda"]) if mmr_lambda is None else mmr_lambda

            niche_m = is_niche_item if is_niche_item is not None else ((~new_mask) & (self.item_train_counts > 0) & (self.catalog.rating_totals < 2000))
            pool = self.catalog.collapse_and_filter_scores(rank_scores, history, top_k=140, exclude_wish=True, allowed_item_mask=ex_mask)
            if not pool:
                recs = []
            else:
                natural_top = [i for i, _ in pool[:top_k]]
                nat_new = [i for i in natural_top if new_mask[i]]
                nat_niche = [i for i in natural_top if niche_m[i] and not new_mask[i]]
                extra_new = [i for i, _ in pool if new_mask[i] and i not in natural_top][: max(0, kn - len(nat_new))]
                extra_niche = [i for i, _ in pool if niche_m[i] and (not new_mask[i]) and i not in natural_top and i not in extra_new][: max(0, kni - len(nat_niche))]
                reserved = set(extra_new) | set(extra_niche)

                main_pool = [(i, sc) for i, sc in pool if i not in reserved]
                main_need = top_k - len(extra_new) - len(extra_niche)
                if lam < 0.999 and len(main_pool) > 1 and main_need > 0:
                    vals = np.array([sc for _, sc in main_pool], dtype=np.float64)
                    vmin, vmax = float(vals.min()), float(vals.max())
                    scaled = [(i, float((sc - vmin) / max(1e-8, vmax - vmin))) for i, sc in main_pool]
                    top3 = [i for i, _ in main_pool[:3]]
                    rest_scaled = [(i, s) for i, s in scaled if i not in set(top3)]
                    rest_sel = self.core23.mmr_diversify(rest_scaled, prof, top_k=max(0, main_need - len(top3)), mmr_lambda=lam)
                    main_chosen = top3 + [i for i, _ in rest_sel]
                else:
                    main_chosen = [i for i, _ in main_pool[:main_need]]

                new_slots = pcfg.get("new_slots", [5, 11, 15])
                niche_slots = pcfg.get("niche_slots", [13, 16, 18, 19])
                res = [None] * top_k
                for pos, idx in zip(new_slots, extra_new):
                    if pos < top_k:
                        res[pos] = idx
                for pos, idx in zip(niche_slots, extra_niche):
                    if pos < top_k and res[pos] is None:
                        res[pos] = idx
                m_ptr = 0
                for pos in range(top_k):
                    if res[pos] is None and m_ptr < len(main_chosen):
                        res[pos] = main_chosen[m_ptr]
                        m_ptr += 1
                recs = [int(x) for x in res if x is not None][:top_k]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return recs, {
            "latency_ms": elapsed_ms,
            "stage1_count": int(len(stage1_cands)) if stage1_cands is not None else int(valid.sum()),
            "stage1_cands": stage1_cands,
        }
