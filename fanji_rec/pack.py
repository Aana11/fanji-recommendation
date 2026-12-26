"""Async-Catalog-Compatible Core 3.0 ModelPack Exporter, Verifier & Pure-NumPy/SciPy Serving Engine.

Format `core30-fp16-v2` (default):
  - ZERO PyTorch dependency at serving/inference time (pure NumPy + SciPy).
  - Subject-ID-keyed alignment: decouples collaborative model artifacts from positional
    catalog row indices! When Bangumi Archive & EmbeddingGemma add new seasonal anime
    between model retrains, `Core30ServingEngine` dynamically re-binds all trained
    `subject_id`s to the new catalog and automatically projects every brand-new unseen
    anime through the three EmbeddingGemma 256D zero-shot collaborative bridges
    (EDLAE SVD Bridge, Mult-VAE++ Cosine Decoder Bridge, ALS++ Factor Bridge) + Core 2.3!
  - Backward-compatible with `core30-fp16-v1` (index-keyed) when catalog matches exactly.
  - Supports all 6 serving/lab comparison modes:
      `pareto`, `hybrid`, `edlae`, `multvae`, `als`, `core23`
  - Provides structured human-readable recommendation explanations (anchor anime from user
    history, shared content tags/studio, normalized channel breakdown, zero-shot bridge &
    Pareto slot indicators) and hybrid/CF/semantic similar-anime retrieval.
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
from .constants import DIMENSION, PACK_FORMAT_V1, PACK_FORMAT_V2, SCHEMA_VERSION
from .core23 import Core23Engine, Core23Profile
from .pipeline import ModelPackManifest, file_sha256
from .scoring import (
    build_negative_indices,
    build_user_vector,
    relative_recency,
    round_robin_union,
    top_k_indices,
    top_tail_norm,
)

SUPPORTED_ALGORITHMS = ("pareto", "hybrid", "edlae", "multvae", "als", "core23")

FROZEN_SERVING_DEFAULTS = {
    "recall_budget": 500,
    "channel_quotas": {
        "edlae": 0.38,
        "multvae": 0.28,
        "als": 0.20,
        "core23": 0.16,
        "new_item_bridge": 0.18,
    },
    "edlae_neg_penalty": 0.20,
    "inference_recency_half_life_years": 1.0,
    "inference_recency_floor": 0.50,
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


def fit_aligned_edlae_bridge(
    edlae,
    content_vecs: np.ndarray,
    item_counts: np.ndarray,
    reg: float = 30.0,
) -> np.ndarray:
    """Fit EmbeddingGemma 256D -> EDLAE lr_V.T weighted Ridge map in the exact SVD coordinate system."""
    assert edlae.lr_V is not None, "Call edlae.build_compressed_variants() before fit_aligned_edlae_bridge()"
    warm_idx = edlae.active_items
    C_w = content_vecs[warm_idx].astype(np.float64)
    Y_w = edlae.lr_V.T.astype(np.float64)  # (n_act, r)
    w_s = np.log1p(item_counts[warm_idx].astype(np.float64))
    w_s = w_s / (w_s.mean() + 1e-12)
    Cw = C_w * w_s[:, None]
    d = C_w.shape[1]
    return np.linalg.solve(Cw.T @ C_w + reg * np.eye(d), Cw.T @ Y_w).astype(np.float32)


def export_core30_model_pack(
    out_dir: Path,
    model_version: str,
    dataset_version: str,
    catalog: Catalog,
    edlae,
    edlae_bridge_W: np.ndarray,
    mvae,
    als,
    item_train_counts: np.ndarray,
    hyperparams: dict,
    validation_metrics: Optional[dict] = None,
    quality_gate_passed: bool = True,
) -> ModelPackManifest:
    """Export trained EDLAE + Mult-VAE++ + ALS++ into async-compatible `core30-fp16-v2` pack."""
    import torch
    import torch.nn.functional as F

    out_dir.mkdir(parents=True, exist_ok=True)
    assert edlae.lr_U is not None and edlae.lr_V is not None and edlae.lr_res_sparse is not None
    assert mvae.net is not None and als.item_factors is not None and als.YtY_reg is not None

    idx_to_sid = catalog.idx_to_id.astype(np.int32)

    # 1. EDLAE Compact (subject_id-keyed active items + local-index residual CSR over active items)
    ed_active_sids = idx_to_sid[edlae.active_items]
    g2a = np.full(catalog.n_items, -1, dtype=np.int32)
    g2a[edlae.active_items] = np.arange(len(edlae.active_items), dtype=np.int32)
    res_coo = edlae.lr_res_sparse.tocoo()
    loc_r = g2a[res_coo.row]
    loc_c = g2a[res_coo.col]
    keep = (loc_r >= 0) & (loc_c >= 0)
    res_local = sp.csr_matrix(
        (res_coo.data[keep].astype(np.float32), (loc_r[keep], loc_c[keep])),
        shape=(len(edlae.active_items), len(edlae.active_items)),
        dtype=np.float32,
    )

    nz_counts_idx = np.flatnonzero(item_train_counts > 0).astype(np.int32)
    trained_count_sids = idx_to_sid[nz_counts_idx]
    trained_count_vals = item_train_counts[nz_counts_idx].astype(np.int32)

    edlae_path = out_dir / "edlae_compact.npz"
    np.savez(
        edlae_path,
        pack_format=np.array(PACK_FORMAT_V2),
        active_subject_ids=ed_active_sids,
        lr_U=edlae.lr_U.astype(np.float16),
        lr_V=edlae.lr_V.astype(np.float16),
        res_local_indptr=res_local.indptr.astype(np.int32),
        res_local_indices=res_local.indices.astype(np.int32),
        res_local_data=res_local.data.astype(np.float16),
        bridge_W=edlae_bridge_W.astype(np.float16),
        trained_count_sids=trained_count_sids,
        trained_count_vals=trained_count_vals,
    )

    # 2. Mult-VAE++ fp16 (subject_id-keyed sparse-gather layout; training-only enc_logvar stripped)
    mv_active_sids = idx_to_sid[mvae.active_items]
    net = mvae.net
    with torch.no_grad():
        enc_pos_w = net.enc_pos.weight.detach().cpu().numpy().T.astype(np.float16)
        enc_pos_b = net.enc_pos.bias.detach().cpu().numpy().astype(np.float32)
        enc_neg_w = net.enc_neg.weight.detach().cpu().numpy().T.astype(np.float16)
        ln1_w = net.ln1.weight.detach().cpu().numpy().astype(np.float32)
        ln1_b = net.ln1.bias.detach().cpu().numpy().astype(np.float32)
        enc_mu_w = net.enc_mu.weight.detach().cpu().numpy().T.astype(np.float16)
        enc_mu_b = net.enc_mu.bias.detach().cpu().numpy().astype(np.float32)
        item_dec_norm = F.normalize(net.item_dec.detach(), p=2, dim=1).cpu().numpy().astype(np.float16)
        item_bias = net.item_bias.detach().cpu().numpy().astype(np.float32)

    mvae_path = out_dir / "multvae_fp16.npz"
    np.savez(
        mvae_path,
        pack_format=np.array(PACK_FORMAT_V2),
        active_subject_ids=mv_active_sids,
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
        bridge_W=(
            mvae.content_bridge_W
            if mvae.content_bridge_W is not None
            else np.zeros((DIMENSION, mvae.latent_dim), dtype=np.float32)
        ).astype(np.float16),
    )

    # 3. ALS++ fp16 (store ONLY warm subject_ids with deg > 0 + bridge_W so cold & brand-new items rebuild identically!)
    als_deg = (als.item_deg if als.item_deg is not None else item_train_counts).astype(np.int32)
    warm_als_idx = np.flatnonzero(als_deg > 0).astype(np.int32)
    als_path = out_dir / "als_fp16.npz"
    np.savez(
        als_path,
        pack_format=np.array(PACK_FORMAT_V2),
        factors=np.int32(als.factors),
        regularization=np.float32(als.regularization),
        deg_reg_power=np.float32(als.deg_reg_power),
        alpha=np.float32(als.alpha),
        log_conf=np.bool_(als.log_conf),
        trained_subject_ids=idx_to_sid[warm_als_idx],
        trained_item_factors=als.item_factors[warm_als_idx].astype(np.float16),
        trained_item_deg=als_deg[warm_als_idx].astype(np.int32),
        YtY_reg=als.YtY_reg.astype(np.float32),
        bridge_W=(
            als.content_W
            if als.content_W is not None
            else np.zeros((DIMENSION, als.factors), dtype=np.float32)
        ).astype(np.float16),
    )

    artifacts = {}
    for p in (edlae_path, mvae_path, als_path):
        sz, sha = file_sha256(p)
        artifacts[p.name] = {"bytes": sz, "sha256": sha}

    full_hp = {
        "pack_format": PACK_FORMAT_V2,
        "async_catalog_compatible": True,
        "embedding_version": catalog.embedding_version,
        "embedding_model_sha256": catalog.model_sha256,
        "embedding_dimension": DIMENSION,
        "catalog_base_sha256": catalog.base_sha256,
        "trained_catalog_anime_count": catalog.n_items,
        "models": hyperparams,
        "serving_defaults": FROZEN_SERVING_DEFAULTS,
    }
    manifest = ModelPackManifest(
        schema_version=SCHEMA_VERSION,
        model_version=model_version,
        created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        dataset_version=dataset_version,
        catalog_vector_version=catalog.vector_version,
        model_family="Core30_Hybrid_EDLAE_MultVAEpp_ALSpp_EmbeddingGemma",
        hyperparams=full_hp,
        quantization="fp16",
        quality_gate_passed=quality_gate_passed,
        validation_metrics=validation_metrics or {},
        artifacts=artifacts,
    )
    (out_dir / "pack_manifest.json").write_text(
        json.dumps(asdict(manifest), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def verify_pack_integrity(
    pack_dir: Path,
    catalog: Optional[Catalog] = None,
    allow_async_catalog: bool = True,
) -> dict:
    """Verify pack_manifest.json schema, embedding space compatibility, and SHA-256 of all binaries."""
    mpath = pack_dir / "pack_manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing pack_manifest.json in {pack_dir}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {manifest.get('schema_version')}")

    hp = manifest.get("hyperparams", {})
    pack_fmt = str(hp.get("pack_format", PACK_FORMAT_V1))
    is_v2 = pack_fmt == PACK_FORMAT_V2

    if catalog is not None:
        exp_ver = catalog.vector_version
        got_ver = int(manifest["catalog_vector_version"])
        if is_v2 and allow_async_catalog:
            # Verify embedding space compatibility instead of locking to a single weekly catalog snapshot
            pack_emb_sha = str(hp.get("embedding_model_sha256", ""))
            if pack_emb_sha and catalog.model_sha256 and pack_emb_sha != catalog.model_sha256:
                raise ValueError(
                    f"EmbeddingGemma modelSha256 mismatch: pack={pack_emb_sha}, catalog={catalog.model_sha256}"
                )
            pack_dim = int(hp.get("embedding_dimension", DIMENSION))
            if pack_dim != catalog.vectors.shape[1]:
                raise ValueError(f"Embedding dimension mismatch: pack={pack_dim}, catalog={catalog.vectors.shape[1]}")
        else:
            if exp_ver != got_ver:
                raise ValueError(f"Catalog vectorVersion mismatch: pack={got_ver}, catalog={exp_ver}")
            got_sha = str(hp.get("catalog_base_sha256", ""))
            if got_sha and got_sha != catalog.base_sha256:
                raise ValueError(f"Catalog base SHA-256 mismatch: pack={got_sha}, catalog={catalog.base_sha256}")

    total_bytes = 0
    for fname, meta in manifest["artifacts"].items():
        fpath = pack_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing pack artifact: {fpath}")
        sz, sha = file_sha256(fpath)
        if sz != int(meta["bytes"]) or sha != str(meta["sha256"]):
            raise ValueError(
                f"Checksum mismatch on {fname}: expected ({meta['bytes']}, {meta['sha256']}), got ({sz}, {sha})"
            )
        total_bytes += sz

    return {
        "verified": True,
        "pack_format": pack_fmt,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "manifest": manifest,
    }


def _remap_subject_ids(sids: np.ndarray, catalog: Catalog) -> Tuple[np.ndarray, np.ndarray]:
    """Map stored subject_ids to (kept_local_positions, mapped_catalog_indices) excluding removed/NSFW items."""
    kept_local: List[int] = []
    mapped_global: List[int] = []
    id_to_idx = catalog.id_to_idx
    non_nsfw = catalog.non_nsfw_mask
    for loc_i, sid in enumerate(sids):
        g_idx = id_to_idx.get(int(sid), -1)
        if g_idx >= 0 and non_nsfw[g_idx]:
            kept_local.append(loc_i)
            mapped_global.append(g_idx)
    return np.array(kept_local, dtype=np.int32), np.array(mapped_global, dtype=np.int32)


class Core30ServingEngine:
    """Pure-NumPy/SciPy Production Serving Engine with Async Catalog Alignment & Multi-Algorithm Support."""

    def __init__(
        self,
        pack_dir: Path,
        catalog: Catalog,
        core23_engine: Optional[Core23Engine] = None,
        verify_sha: bool = True,
        allow_async_catalog: bool = True,
    ):
        t0 = time.perf_counter()
        if verify_sha:
            vinfo = verify_pack_integrity(pack_dir, catalog=catalog, allow_async_catalog=allow_async_catalog)
            self.manifest = vinfo["manifest"]
            self.pack_bytes = vinfo["total_bytes"]
            self.pack_format = vinfo["pack_format"]
        else:
            self.manifest = json.loads((pack_dir / "pack_manifest.json").read_text(encoding="utf-8"))
            self.pack_bytes = sum(int(m["bytes"]) for m in self.manifest["artifacts"].values())
            self.pack_format = str(self.manifest.get("hyperparams", {}).get("pack_format", PACK_FORMAT_V1))

        self.pack_dir = Path(pack_dir)
        self.catalog = catalog
        self.n_items = catalog.n_items
        self.core23 = core23_engine if core23_engine is not None else Core23Engine(catalog)
        self.cfg = {
            **FROZEN_SERVING_DEFAULTS,
            **self.manifest.get("hyperparams", {}).get("serving_defaults", {}),
        }
        is_v2 = self.pack_format == PACK_FORMAT_V2

        # ---- 1. Load EDLAE Compact ----
        ed = np.load(pack_dir / "edlae_compact.npz")
        if is_v2 and "active_subject_ids" in ed:
            ed_sids = ed["active_subject_ids"].astype(np.int32)
            ed_keep_loc, self.ed_active = _remap_subject_ids(ed_sids, catalog)
            self.ed_lr_U = ed["lr_U"][ed_keep_loc].astype(np.float32)
            self.ed_lr_V = ed["lr_V"][:, ed_keep_loc].astype(np.float32)

            # Remap local residual CSR (over original active_subject_ids) -> current catalog indices
            orig_n_act = len(ed_sids)
            loc_to_global = np.full(orig_n_act, -1, dtype=np.int32)
            loc_to_global[ed_keep_loc] = self.ed_active
            res_loc = sp.csr_matrix(
                (ed["res_local_data"].astype(np.float32), ed["res_local_indices"].astype(np.int32), ed["res_local_indptr"].astype(np.int32)),
                shape=(orig_n_act, orig_n_act),
                dtype=np.float32,
            ).tocoo()
            gr = loc_to_global[res_loc.row]
            gc = loc_to_global[res_loc.col]
            gm = (gr >= 0) & (gc >= 0)
            self.ed_res = sp.csr_matrix(
                (res_loc.data[gm], (gr[gm], gc[gm])),
                shape=(self.n_items, self.n_items),
                dtype=np.float32,
            )

            self.item_train_counts = np.zeros(self.n_items, dtype=np.int32)
            c_sids = ed["trained_count_sids"].astype(np.int32)
            c_vals = ed["trained_count_vals"].astype(np.int32)
            for sid, cnt in zip(c_sids, c_vals):
                g_i = catalog.id_to_idx.get(int(sid), -1)
                if g_i >= 0 and catalog.non_nsfw_mask[g_i]:
                    self.item_train_counts[g_i] = int(cnt)
            trained_total_ed = len(ed_sids)
            dropped_ed = trained_total_ed - len(self.ed_active)
        else:
            self.ed_active = ed["active_items"].astype(np.int32)
            self.ed_lr_U = ed["lr_U"].astype(np.float32)
            self.ed_lr_V = ed["lr_V"].astype(np.float32)
            self.ed_res = sp.csr_matrix(
                (ed["res_data"].astype(np.float32), ed["res_indices"].astype(np.int32), ed["res_indptr"].astype(np.int32)),
                shape=(self.n_items, self.n_items),
                dtype=np.float32,
            )
            self.item_train_counts = ed["item_train_counts"].astype(np.int32)
            trained_total_ed = len(self.ed_active)
            dropped_ed = 0

        self.ed_g2a = np.full(self.n_items, -1, dtype=np.int32)
        self.ed_g2a[self.ed_active] = np.arange(len(self.ed_active), dtype=np.int32)
        ed_bridge_W = ed["bridge_W"].astype(np.float32)
        self.ed_V_bridge = (catalog.vectors @ ed_bridge_W).astype(np.float32)  # (N, r)

        # ---- 2. Load Mult-VAE++ fp16 ----
        mv = np.load(pack_dir / "multvae_fp16.npz")
        if is_v2 and "active_subject_ids" in mv:
            mv_sids = mv["active_subject_ids"].astype(np.int32)
            mv_keep_loc, self.mv_active = _remap_subject_ids(mv_sids, catalog)
            self.mv_enc_pos_w = mv["enc_pos_w"][mv_keep_loc].astype(np.float32)
            self.mv_enc_neg_w = mv["enc_neg_w"][mv_keep_loc].astype(np.float32)
            self.mv_item_dec = mv["item_dec_norm"][mv_keep_loc].astype(np.float32)
            self.mv_item_bias = mv["item_bias"][mv_keep_loc].astype(np.float32)
        else:
            self.mv_active = mv["active_items"].astype(np.int32)
            self.mv_enc_pos_w = mv["enc_pos_w"].astype(np.float32)
            self.mv_enc_neg_w = mv["enc_neg_w"].astype(np.float32)
            self.mv_item_dec = mv["item_dec_norm"].astype(np.float32)
            self.mv_item_bias = mv["item_bias"].astype(np.float32)

        self.mv_g2a = np.full(self.n_items, -1, dtype=np.int32)
        self.mv_g2a[self.mv_active] = np.arange(len(self.mv_active), dtype=np.int32)
        self.mv_tau = float(mv["tau"])
        self.mv_use_neg = bool(mv["use_neg_channel"])
        self.mv_enc_pos_b = mv["enc_pos_b"].astype(np.float32)
        self.mv_ln1_w = mv["ln1_w"].astype(np.float32)
        self.mv_ln1_b = mv["ln1_b"].astype(np.float32)
        self.mv_enc_mu_w = mv["enc_mu_w"].astype(np.float32)
        self.mv_enc_mu_b = mv["enc_mu_b"].astype(np.float32)
        mv_bridge_W = mv["bridge_W"].astype(np.float32)
        pred_dec = (catalog.vectors @ mv_bridge_W).astype(np.float32)
        pred_dec /= (np.linalg.norm(pred_dec, axis=1, keepdims=True) + 1e-12)
        self.mv_cold_dec = pred_dec  # (N, D)
        self.mv_act_mask = np.zeros(self.n_items, dtype=bool)
        self.mv_act_mask[self.mv_active] = True

        # ---- 3. Load ALS++ fp16 & project brand-new / cold items via EmbeddingGemma bridge ----
        al = np.load(pack_dir / "als_fp16.npz")
        self.als_factors = int(al["factors"])
        self.als_reg = float(al["regularization"])
        self.als_deg_pow = float(al["deg_reg_power"])
        self.als_alpha = float(al["alpha"])
        self.als_log_conf = bool(al["log_conf"])
        self.als_YtY = al["YtY_reg"].astype(np.float32)
        als_bridge_W = al["bridge_W"].astype(np.float32)

        if is_v2 and "trained_subject_ids" in al:
            al_sids = al["trained_subject_ids"].astype(np.int32)
            al_keep_loc, al_global = _remap_subject_ids(al_sids, catalog)
            self.als_Y = np.zeros((self.n_items, self.als_factors), dtype=np.float32)
            als_deg = np.zeros(self.n_items, dtype=np.int32)
            self.als_Y[al_global] = al["trained_item_factors"][al_keep_loc].astype(np.float32)
            als_deg[al_global] = al["trained_item_deg"][al_keep_loc].astype(np.int32)
        else:
            self.als_Y = al["item_factors"].astype(np.float32)
            als_deg = al["item_deg"].astype(np.int32)

        Y_pred = (catalog.vectors @ als_bridge_W).astype(np.float32)
        Y_br = self.als_Y.copy()
        zero_m = als_deg == 0
        Y_br[zero_m] = Y_pred[zero_m]
        sp_m = (als_deg > 0) & (als_deg < 5)
        if np.any(sp_m):
            g = (als_deg[sp_m].astype(np.float32) / 5.0)[:, None]
            Y_br[sp_m] = g * Y_br[sp_m] + (1.0 - g) * Y_pred[sp_m]
        self.als_Y_bridged = Y_br

        # Precompute L2-normalized ALS bridged vectors & EDLAE full item embeddings for fast similar-item search
        als_n = np.linalg.norm(self.als_Y_bridged, axis=1, keepdims=True)
        self._als_norm = (self.als_Y_bridged / np.maximum(als_n, 1e-12)).astype(np.float32)

        ed_full_v = self.ed_V_bridge.copy()
        ed_full_v[self.ed_active] = self.ed_lr_V.T
        ed_n = np.linalg.norm(ed_full_v, axis=1, keepdims=True)
        self._ed_norm = (ed_full_v / np.maximum(ed_n, 1e-12)).astype(np.float32)

        mv_full_dec = self.mv_cold_dec.copy()
        mv_full_dec[self.mv_active] = self.mv_item_dec
        mv_n = np.linalg.norm(mv_full_dec, axis=1, keepdims=True)
        self._mv_norm = (mv_full_dec / np.maximum(mv_n, 1e-12)).astype(np.float32)

        # Compatibility telemetry for async Archive + EmbeddingGemma updates
        non_nsfw_total = int(catalog.non_nsfw_mask.sum())
        untrained_non_nsfw = int((catalog.non_nsfw_mask & (self.item_train_counts == 0)).sum())
        self.compatibility_report = {
            "pack_format": self.pack_format,
            "model_version": self.manifest.get("model_version", ""),
            "dataset_version": self.manifest.get("dataset_version", ""),
            "trained_catalog_vector_version": int(self.manifest.get("catalog_vector_version", 0)),
            "live_catalog_vector_version": catalog.vector_version,
            "exact_catalog_match": int(self.manifest.get("catalog_vector_version", 0)) == catalog.vector_version,
            "async_bridge_active": True,
            "trained_active_items_total": int(trained_total_ed),
            "trained_active_items_mapped": int(len(self.ed_active)),
            "trained_active_items_dropped": int(dropped_ed),
            "live_non_nsfw_items": non_nsfw_total,
            "zero_shot_bridged_items": untrained_non_nsfw,
            "bridge_coverage_ratio": round(1.0, 4),
        }
        self.load_time_sec = time.perf_counter() - t0

    def memory_footprint_mb(self) -> float:
        arrs = [
            self.ed_active, self.ed_g2a, self.ed_lr_U, self.ed_lr_V, self.ed_V_bridge, self.item_train_counts,
            self.ed_res.data, self.ed_res.indices, self.ed_res.indptr,
            self.mv_active, self.mv_g2a, self.mv_enc_pos_w, self.mv_enc_pos_b, self.mv_enc_neg_w,
            self.mv_ln1_w, self.mv_ln1_b, self.mv_enc_mu_w, self.mv_enc_mu_b, self.mv_item_dec, self.mv_item_bias, self.mv_cold_dec,
            self.als_Y, self.als_Y_bridged, self.als_YtY,
            self._als_norm, self._ed_norm, self._mv_norm,
        ]
        return round(sum(a.nbytes for a in arrs) / (1024 * 1024), 2)

    def score_edlae_one(
        self,
        history: List[Tuple[int, int, float]],
        positive_vector: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        neg_pen = float(self.cfg.get("edlae_neg_penalty", 0.20))
        idxs, w = (
            positive_vector
            if positive_vector is not None
            else build_user_vector(self.n_items, history, mode="weighted")
        )
        neg_idx = build_negative_indices(history, self.n_items) if neg_pen > 0 else np.empty(0, dtype=np.int32)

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
            warm_sc += (w @ self.ed_res[idxs]).astype(np.float32)

        bridge_sc = (self.ed_V_bridge @ z).astype(np.float32)
        return warm_sc, bridge_sc, z

    def score_multvae_one(
        self,
        history: List[Tuple[int, int, float]],
        positive_vector: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        idxs, w = (
            positive_vector
            if positive_vector is not None
            else build_user_vector(self.n_items, history, mode="weighted")
        )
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
            neg_idx = build_negative_indices(history, self.n_items)
            if len(neg_idx) > 0:
                a_neg = self.mv_g2a[neg_idx]
                m_neg = a_neg >= 0
                if np.any(m_neg):
                    cnt = int(m_neg.sum())
                    h += (1.0 / math.sqrt(cnt)) * self.mv_enc_neg_w[a_neg[m_neg]].sum(axis=0)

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

    def score_als_one(
        self,
        history: List[Tuple[int, int, float]],
        positive_vector: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        idxs, vals = (
            positive_vector
            if positive_vector is not None
            else build_user_vector(self.n_items, history, mode="weighted")
        )
        if len(idxs) == 0:
            z = np.zeros(self.als_factors, dtype=np.float32)
            zeros = np.zeros(self.n_items, dtype=np.float32)
            return zeros, zeros, z
        Y_u = self.als_Y[idxs]
        cm1 = (
            (self.als_alpha * np.log1p(vals * 2.0)).astype(np.float32)
            if self.als_log_conf
            else (self.als_alpha * vals).astype(np.float32)
        )
        c = cm1 + 1.0
        reg_u = self.als_reg * (float(len(idxs)) ** self.als_deg_pow)
        A = self.als_YtY + (Y_u.T * cm1[None, :]) @ Y_u + np.eye(self.als_factors, dtype=np.float32) * reg_u
        b = (Y_u * c[:, None]).sum(axis=0)
        u_vec = np.linalg.solve(A.astype(np.float64), b.astype(np.float64)).astype(np.float32)
        return (self.als_Y @ u_vec).astype(np.float32), (self.als_Y_bridged @ u_vec).astype(np.float32), u_vec

    def user_hybrid_embedding(self, history: List[Tuple[int, int, float]], c23_profile: Optional[Core23Profile] = None) -> np.ndarray:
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

    def _explain_recommendations(
        self,
        rec_indices: List[int],
        history: List[Tuple[int, int, float]],
        prof: Core23Profile,
        e_w: np.ndarray,
        m_w: np.ndarray,
        a_w: np.ndarray,
        c_a: np.ndarray,
        cold_sc: np.ndarray,
        new_mask: np.ndarray,
        niche_mask: np.ndarray,
        slot_tags: Dict[int, str],
        positive_vector: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Dict[int, dict]:
        """Generate faithful, evidence-backed explanations for each recommended anime."""
        pos_idxs, pos_ws = (
            positive_vector
            if positive_vector is not None
            else build_user_vector(self.n_items, history, mode="weighted")
        )
        # Map top positive history items for anchor attribution
        hist_rating: Dict[int, float] = {int(i): float(r) for i, _, r in history}
        if len(pos_idxs) > 0:
            order = np.argsort(-pos_ws)[:80]
            h_idxs = pos_idxs[order]
            h_ws = pos_ws[order]
            h_vecs = self.catalog.vectors[h_idxs]  # (H, 256)
            h_ed_u = np.zeros((len(h_idxs), self.ed_lr_U.shape[1]), dtype=np.float32)
            h_a = self.ed_g2a[h_idxs]
            hm = h_a >= 0
            if np.any(hm):
                h_ed_u[hm] = self.ed_lr_U[h_a[hm]]
        else:
            h_idxs = np.empty(0, dtype=np.int32)
            h_ws = np.empty(0, dtype=np.float32)
            h_vecs = np.zeros((0, DIMENSION), dtype=np.float32)
            h_ed_u = np.zeros((0, self.ed_lr_U.shape[1]), dtype=np.float32)

        top_user_tags = {t for t, w in sorted(prof.tag_affinity.items(), key=lambda kv: -kv[1])[:18] if w > 0}
        explanations: Dict[int, dict] = {}
        res_csc = None  # lazy only if needed

        for idx in rec_indices:
            sub = self.catalog.subjects[idx]
            is_cold = bool(new_mask[idx])
            is_niche = bool(niche_mask[idx])
            anchors: List[dict] = []

            if len(h_idxs) > 0:
                sem_sims = h_vecs @ self.catalog.vectors[idx]
                ed_a = int(self.ed_g2a[idx])
                if ed_a >= 0 and not is_cold:
                    cf_contrib = (h_ed_u @ self.ed_lr_V[:, ed_a]) * h_ws
                    # Add sparse residual contribution where present
                    indptr = self.ed_res.indptr
                    indices = self.ed_res.indices
                    data = self.ed_res.data
                    for hi_pos, g_h in enumerate(h_idxs):
                        s0, e0 = indptr[g_h], indptr[g_h + 1]
                        if e0 > s0:
                            # binary search since CSR indices are sorted or scan short row (<=80)
                            row_c = indices[s0:e0]
                            matches = np.nonzero(row_c == idx)[0]
                            if len(matches) > 0:
                                cf_contrib[hi_pos] += float(data[s0 + matches[0]]) * float(h_ws[hi_pos])
                    # Normalize blend of CF anchor strength + semantic similarity
                    cf_max = float(np.max(cf_contrib)) if len(cf_contrib) > 0 else 0.0
                    cf_norm = np.clip(cf_contrib / max(cf_max, 1e-6), 0.0, 1.0) if cf_max > 0 else np.zeros_like(cf_contrib)
                    comb = 0.68 * cf_norm + 0.32 * np.clip(sem_sims, 0.0, 1.0)
                else:
                    # Zero-shot new anime: combine EDLAE bridge dot product + EmbeddingGemma semantic cosine
                    br_contrib = (h_ed_u @ self.ed_V_bridge[idx]) * h_ws
                    br_max = float(np.max(br_contrib)) if len(br_contrib) > 0 else 0.0
                    br_norm = np.clip(br_contrib / max(br_max, 1e-6), 0.0, 1.0) if br_max > 0 else np.zeros_like(br_contrib)
                    comb = 0.45 * br_norm + 0.55 * np.clip(sem_sims, 0.0, 1.0)

                best_pos = np.argsort(-comb)[:3]
                for bp in best_pos:
                    g_h = int(h_idxs[bp])
                    hs = self.catalog.subjects[g_h]
                    anchors.append({
                        "subjectId": hs.subject_id,
                        "title": hs.display_title,
                        "userRating": hist_rating.get(g_h, 0.0),
                        "semanticSim": round(float(sem_sims[bp]), 3),
                        "anchorStrength": round(float(comb[bp]), 3),
                    })

            matched_tags = [t for t in sub.content_tags if t in top_user_tags][:4]
            matched_creators = [c for c in sub.creators if prof.creator_affinity.get(c, 0.0) > 0.4][:2]
            slot_kind = slot_tags.get(idx, "core_relevance")

            reasons: List[str] = []
            if is_cold:
                reasons.append("EmbeddingGemma 256D 零样本内容桥召回（未参与协同训练的新作）")
            if anchors:
                names = "、".join(f"《{a['title']}》" for a in anchors[:2])
                reasons.append(f"与你看过的 {names} 在协同偏好与语义空间高度相近")
            if matched_tags:
                reasons.append("契合偏好标签：" + " / ".join(matched_tags[:3]))
            if matched_creators:
                reasons.append("制作/主创关联：" + " / ".join(matched_creators))
            if slot_kind == "new_discovery":
                reasons.append("Pareto 新番探索槽位保障")
            elif slot_kind == "niche_discovery" or is_niche:
                reasons.append("长尾口碑冷门佳作发掘")

            explanations[idx] = {
                "summary": reasons[0] if reasons else "多路协同与内容语义综合匹配",
                "reasons": reasons,
                "anchors": anchors,
                "matchedTags": matched_tags,
                "matchedCreators": matched_creators,
                "isZeroShotBridge": is_cold,
                "isNiche": is_niche,
                "paretoSlot": slot_kind,
                "trainedInteractions": int(self.item_train_counts[idx]),
                "channels": {
                    "edlae": round(float(e_w[idx]), 4),
                    "multvae": round(float(m_w[idx]), 4),
                    "als": round(float(a_w[idx]), 4),
                    "core23": round(float(c_a[idx]), 4),
                    "bridge": round(float(cold_sc[idx]), 4) if is_cold else 0.0,
                },
            }
        return explanations

    def recommend_one(
        self,
        history: List[Tuple[int, int, float]],
        top_k: int = 20,
        algorithm: str = "pareto",
        budget: Optional[int] = None,
        is_new_item: Optional[np.ndarray] = None,
        is_niche_item: Optional[np.ndarray] = None,
        exists_mask: Optional[np.ndarray] = None,
        c23_scores: Optional[np.ndarray] = None,
        c23_profile: Optional[Core23Profile] = None,
        use_pareto: Optional[bool] = None,
        k_new_quota: Optional[int] = None,
        k_niche_quota: Optional[int] = None,
        mmr_lambda: Optional[float] = None,
        timestamps: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
        include_explanations: bool = False,
        discovery_batch: Optional[int] = None,
        discovery_rng=None,
    ) -> Tuple[List[int], dict]:
        """Unified Core 3.0 inference supporting all 6 algorithms (pareto/hybrid/edlae/multvae/als/core23)."""
        algo = (algorithm or "pareto").lower().strip()
        if algo not in SUPPORTED_ALGORITHMS:
            raise ValueError(f"Unsupported algorithm '{algorithm}'. Choose from {SUPPORTED_ALGORITHMS}")

        t0 = time.perf_counter()
        ex_mask = exists_mask if exists_mask is not None else self.catalog.non_nsfw_mask
        valid = ex_mask.copy()
        for idx, _, _ in history:
            if 0 <= idx < self.n_items:
                valid[idx] = False

        new_mask = is_new_item if is_new_item is not None else (self.item_train_counts == 0)
        warm_v = valid & (~new_mask) & (self.item_train_counts > 0)
        new_v = valid & new_mask
        niche_m = (
            is_niche_item
            if is_niche_item is not None
            else ((~new_mask) & (self.item_train_counts > 0) & (self.catalog.rating_totals < 2000))
        )

        prof = (
            c23_profile
            if c23_profile is not None
            else self.core23.build_profile(history, timestamps=timestamps, now_ts=now_ts)
        )
        if c23_scores is not None:
            sc_c = c23_scores
        elif hasattr(self.core23, "score_all_tcut"):
            sc_c = self.core23.score_all_tcut(prof, seed=42)
        else:
            sc_c = self.core23.score_all(prof, seed=42)

        # Single-pass soft relative recency decay on positive CF signals (zero extra CF pass;
        # undated/invalid/future entries stay at 1.0; dormant users are not penalized).
        recency = relative_recency(
            len(history),
            timestamps,
            now_ts,
            float(self.cfg.get("inference_recency_half_life_years", 0.0)),
            float(self.cfg.get("inference_recency_floor", 0.50)),
        )
        positive_vector = (
            build_user_vector(self.n_items, history, mode="weighted", recency=recency)
            if recency is not None
            else None
        )

        # Compute base channels as needed (for explanations or hybrid/pareto we compute all 3 CF channels)
        need_all_cf = algo in ("pareto", "hybrid") or include_explanations
        sc_ew, sc_eb = (self.score_edlae_one(history, positive_vector=positive_vector)[:2] if (need_all_cf or algo == "edlae") else (np.zeros(self.n_items, dtype=np.float32), np.zeros(self.n_items, dtype=np.float32)))
        sc_mw, sc_mb = (self.score_multvae_one(history, positive_vector=positive_vector)[:2] if (need_all_cf or algo == "multvae") else (np.zeros(self.n_items, dtype=np.float32), np.zeros(self.n_items, dtype=np.float32)))
        sc_aw, sc_ab = (self.score_als_one(history, positive_vector=positive_vector)[:2] if (need_all_cf or algo == "als") else (np.zeros(self.n_items, dtype=np.float32), np.zeros(self.n_items, dtype=np.float32)))

        e_w = top_tail_norm(sc_ew, warm_v) if (need_all_cf or algo == "edlae") else np.zeros(self.n_items, dtype=np.float32)
        m_w = top_tail_norm(sc_mw, warm_v) if (need_all_cf or algo == "multvae") else np.zeros(self.n_items, dtype=np.float32)
        a_w = top_tail_norm(sc_aw, warm_v) if (need_all_cf or algo == "als") else np.zeros(self.n_items, dtype=np.float32)
        c_a = top_tail_norm(sc_c, valid)

        bcw = self.cfg.get("cold_item_bridge_weights", FROZEN_SERVING_DEFAULTS["cold_item_bridge_weights"])
        m_n = top_tail_norm(sc_mb, new_v) if (need_all_cf or algo == "multvae") else np.zeros(self.n_items, dtype=np.float32)
        e_n = top_tail_norm(sc_eb, new_v) if (need_all_cf or algo == "edlae") else np.zeros(self.n_items, dtype=np.float32)
        a_n = top_tail_norm(sc_ab, new_v) if (need_all_cf or algo == "als") else np.zeros(self.n_items, dtype=np.float32)
        c_n = top_tail_norm(sc_c, new_v)
        cold_sc = (
            float(bcw["multvae_bridge"]) * m_n
            + float(bcw["edlae_bridge"]) * e_n
            + float(bcw["als_bridge"]) * a_n
            + float(bcw["core23_content"]) * c_n
        ).astype(np.float32)

        stage1_cands = None
        slot_tags: Dict[int, str] = {}
        eff_pareto = (algo == "pareto") if use_pareto is None else bool(use_pareto)
        eff_budget = int(self.cfg.get("recall_budget", 500)) if budget is None else budget

        if algo == "core23":
            recs = [i for i, _ in self.core23.recommend(history, top_k=top_k, precomputed_scores=sc_c, profile=prof, allowed_item_mask=ex_mask)]
        elif algo == "edlae":
            ed_blended = np.where(new_mask, 0.80 * e_n, e_w).astype(np.float32)
            recs = [i for i, _ in self.catalog.collapse_and_filter_scores(ed_blended, history, top_k=top_k, allowed_item_mask=ex_mask)]
        elif algo == "multvae":
            mv_blended = np.where(new_mask, 0.82 * m_n, m_w).astype(np.float32)
            recs = [i for i, _ in self.catalog.collapse_and_filter_scores(mv_blended, history, top_k=top_k, allowed_item_mask=ex_mask)]
        elif algo == "als":
            als_blended = np.where(new_mask, 0.80 * a_n, a_w).astype(np.float32)
            recs = [i for i, _ in self.catalog.collapse_and_filter_scores(als_blended, history, top_k=top_k, allowed_item_mask=ex_mask)]
        else:
            # Hybrid or Pareto (Core 3.0)
            acw = self.cfg.get("adaptive_content_weights", FROZEN_SERVING_DEFAULTS["adaptive_content_weights"])
            w_c = (
                float(acw["cold_le_14"])
                if len(history) <= 14
                else (float(acw["medium_le_49"]) if len(history) <= 49 else float(acw["active_gt_49"]))
            )
            wcw = self.cfg.get("warm_cf_weights", FROZEN_SERVING_DEFAULTS["warm_cf_weights"])
            warm_sc = (
                (1.0 - w_c)
                * (float(wcw["edlae"]) * e_w + float(wcw["multvae"]) * m_w + float(wcw["als"]) * a_w)
                + w_c * c_a
            )
            cold_scale = float(self.cfg.get("cold_item_scale", 0.82))
            blended = np.where(new_mask, cold_scale * cold_sc, warm_sc).astype(np.float32)

            if eff_budget is not None and eff_budget > 0:
                cq = self.cfg.get("channel_quotas", FROZEN_SERVING_DEFAULTS["channel_quotas"])
                ch_e = top_k_indices(sc_ew, warm_v, max(120, eff_budget // 2))
                ch_m = top_k_indices(sc_mw, warm_v, max(100, eff_budget // 2))
                ch_a = top_k_indices(sc_ab, valid, max(80, eff_budget // 3))
                ch_c = top_k_indices(sc_c, valid, max(80, eff_budget // 3))
                ch_new = top_k_indices(cold_sc, new_v, max(45, eff_budget // 5))
                stage1_cands = round_robin_union(
                    [
                        (ch_e, int(eff_budget * float(cq["edlae"]))),
                        (ch_m, int(eff_budget * float(cq["multvae"]))),
                        (ch_a, int(eff_budget * float(cq["als"]))),
                        (ch_c, int(eff_budget * float(cq["core23"]))),
                        (ch_new, int(eff_budget * float(cq["new_item_bridge"]))),
                    ],
                    budget=eff_budget,
                )
                rank_scores = np.full(self.n_items, -1e9, dtype=np.float32)
                rank_scores[stage1_cands] = blended[stage1_cands]
            else:
                rank_scores = blended

            if not eff_pareto:
                recs = [i for i, _ in self.catalog.collapse_and_filter_scores(rank_scores, history, top_k=top_k, allowed_item_mask=ex_mask)]
            else:
                pcfg = self.cfg.get("pareto", FROZEN_SERVING_DEFAULTS["pareto"])
                kn = int(pcfg["k_new_quota"]) if k_new_quota is None else k_new_quota
                kni = int(pcfg["k_niche_quota"]) if k_niche_quota is None else k_niche_quota
                lam = float(pcfg["mmr_lambda"]) if mmr_lambda is None else mmr_lambda

                pool = self.catalog.collapse_and_filter_scores(rank_scores, history, top_k=140, exclude_wish=True, allowed_item_mask=ex_mask)
                def select_pareto(pool):
                    if not pool:
                        recs = []
                    else:
                        new_slots = [p for p in pcfg.get("new_slots", [5, 11, 15]) if p < top_k]
                        niche_slots = [p for p in pcfg.get("niche_slots", [13, 16, 18, 19]) if p < top_k and p not in new_slots]
                        natural_top = [i for i, _ in pool[:top_k]]
                        nat_new = [i for i in natural_top if new_mask[i]]
                        nat_niche = [i for i in natural_top if niche_m[i] and not new_mask[i]]
                        extra_new = [i for i, _ in pool if new_mask[i] and i not in natural_top][: min(len(new_slots), max(0, kn - len(nat_new)))]
                        extra_niche = [
                            i
                            for i, _ in pool
                            if niche_m[i] and (not new_mask[i]) and i not in natural_top and i not in extra_new
                        ][: min(len(niche_slots), max(0, kni - len(nat_niche)))]
                        reserved = set(extra_new) | set(extra_niche)
                        for i in extra_new:
                            slot_tags[i] = "new_discovery"
                        for i in extra_niche:
                            slot_tags[i] = "niche_discovery"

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

                        res: List[Optional[int]] = [None] * top_k
                        for pos, idx in zip(new_slots, extra_new):
                            res[pos] = idx
                        for pos, idx in zip(niche_slots, extra_niche):
                            if res[pos] is None:
                                res[pos] = idx
                        m_ptr = 0
                        for pos in range(top_k):
                            if res[pos] is None and m_ptr < len(main_chosen):
                                res[pos] = main_chosen[m_ptr]
                                m_ptr += 1
                        recs = [int(x) for x in res if x is not None][:top_k]
                    return recs

                recs = select_pareto(pool)

        contexts = {}
        if discovery_batch is not None:
            from .exploration import mix
            if algo != "pareto" or not eff_pareto or top_k != 20:
                raise ValueError("Discovery requires Pareto 20")
            recs, contexts = mix(self.catalog, history, ex_mask, recs, blended, c_a, slot_tags,
                                 discovery_batch, now_ts or time.time(), select_pareto, discovery_rng)

        explanations = (
            self._explain_recommendations(
                recs, history, prof, e_w, m_w, a_w, c_a, cold_sc, new_mask, niche_m, slot_tags,
                positive_vector=positive_vector,
            )
            if include_explanations
            else {}
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return recs, {
            "algorithm": algo,
            "latency_ms": round(elapsed_ms, 2),
            "stage1_count": int(len(stage1_cands)) if stage1_cands is not None else int(valid.sum()),
            "stage1_cands": stage1_cands,
            "contexts": contexts,
            "explanations": explanations,
        }

    def similar_items(
        self,
        subject_id: int,
        top_k: int = 16,
        mode: str = "hybrid",
        exclude_same_series: bool = True,
    ) -> Tuple[List[dict], dict]:
        """Retrieve similar anime via collaborative + semantic spaces (supports untrained new items via bridge!)."""
        t0 = time.perf_counter()
        idx = self.catalog.id_to_idx.get(int(subject_id), -1)
        if idx < 0 or self.catalog.subjects[idx].nsfw:
            raise KeyError(f"Subject {subject_id} not found in non-NSFW catalog")

        is_cold = int(self.item_train_counts[idx]) == 0
        sem_sims = (self.catalog.vectors @ self.catalog.vectors[idx]).astype(np.float32)

        ed_sims = (self._ed_norm @ self._ed_norm[idx]).astype(np.float32)
        # Boost exact EDLAE sparse residual neighbors for warm items
        if not is_cold:
            s0, e0 = self.ed_res.indptr[idx], self.ed_res.indptr[idx + 1]
            if e0 > s0:
                r_cols = self.ed_res.indices[s0:e0]
                r_vals = self.ed_res.data[s0:e0]
                rmax = float(np.max(np.abs(r_vals))) if len(r_vals) > 0 else 1.0
                ed_sims[r_cols] += 0.25 * (r_vals / max(rmax, 1e-6))

        mv_sims = (self._mv_norm @ self._mv_norm[idx]).astype(np.float32)
        als_sims = (self._als_norm @ self._als_norm[idx]).astype(np.float32)
        cf_sims = (0.48 * ed_sims + 0.34 * mv_sims + 0.18 * als_sims).astype(np.float32)

        m = (mode or "hybrid").lower().strip()
        if m == "semantic":
            combined = sem_sims
        elif m == "cf":
            combined = cf_sims
        else:
            w_sem = 0.50 if is_cold else 0.25
            combined = (1.0 - w_sem) * cf_sims + w_sem * sem_sims

        valid = self.catalog.non_nsfw_mask.copy()
        valid[idx] = False
        src_series = self.catalog.idx_to_series[idx]

        # Collapse to mainline entries, optionally excluding the query's own franchise
        scores = combined.astype(np.float64, copy=True)
        scores[~valid] = -1e18
        k_pool = min(max(top_k * 20, 400), self.n_items)
        top_cand = np.argpartition(scores, -k_pool)[-k_pool:]
        top_cand = top_cand[np.argsort(-scores[top_cand], kind="mergesort")]

        src_tags = self.catalog.content_tag_sets[idx]
        results: List[dict] = []
        used_series: Set[str] = {src_series} if exclude_same_series else set()
        used_entries: Set[int] = {idx}
        for c_idx in top_cand:
            c_idx = int(c_idx)
            if scores[c_idx] <= -1e17:
                break
            e_idx = int(self.catalog.entry_idx_for_item[c_idx])
            if e_idx < 0 or e_idx in used_entries:
                continue
            sk = self.catalog.idx_to_series[e_idx]
            if sk in used_series:
                continue
            used_series.add(sk)
            used_entries.add(e_idx)
            sub = self.catalog.subjects[e_idx]
            shared = sorted(src_tags & self.catalog.content_tag_sets[e_idx])[:4]
            results.append({
                "idx": e_idx,
                "subjectId": sub.subject_id,
                "score": round(float(combined[c_idx]), 4),
                "cfSim": round(float(cf_sims[c_idx]), 4),
                "semanticSim": round(float(sem_sims[c_idx]), 4),
                "sharedTags": shared,
                "isZeroShotBridge": bool(self.item_train_counts[e_idx] == 0),
            })
            if len(results) >= top_k:
                break

        return results, {
            "querySubjectId": int(subject_id),
            "queryIsZeroShotBridge": is_cold,
            "mode": m,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
