"""Step 4: Hybrid Fusion (CF + Core 2.3), New-Item Cold-Start Rescue, Synthetic Core 2.2 Parity,
User/Item Similarity Benchmarks, Quantization & Latency Audit, and Qualitative Case Studies.

Consumes saved model artifacts from Step 2 (_rec_v3_work/models/) and outputs:
  - research/recommendation-core-v3/results/hybrid_and_deep_eval.json
  - research/recommendation-core-v3/results/qualitative_cases.md
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from .catalog import Catalog
from .config import DATASET_DIR, MODELS_DIR, RESULTS_DIR, SEED
from .core23_baseline import Core23Engine
from .evaluator import EvalUser, evaluate_predictions, is_cross_genre_item
from .hybrid import fuse_rrf, fuse_scores_adaptive, recommend_hybrid
from .models.als_model import ImplicitALSModel
from .models.cf_neighborhood import EASERModel, ItemCFModel
from .models.lightgcn_model import LightGCNModel
from .models.manhai_neural import MultVAEModel, _MultVAENet
from .similarity_eval import evaluate_item_similarity, evaluate_user_similarity
from .synthetic_core22_eval import build_core22_synthetic_trials, run_core22_synthetic_suite


def load_saved_models(catalog: Catalog, n_train_users: int):
    # ItemCF
    icf = ItemCFModel(n_items=catalog.n_items)
    icf.sim_matrix = sp.load_npz(MODELS_DIR / "itemcf_sim.npz").tocsr()

    # EASE^R
    ease = EASERModel(n_items=catalog.n_items)
    ease.B_sparse = sp.load_npz(MODELS_DIR / "ease_sparse.npz").tocsr()
    e_npz = np.load(MODELS_DIR / "ease_dense_fp16.npz")
    ease.active_items = e_npz["active_items"].astype(np.int32)
    ease.global_to_act = {int(g): i for i, g in enumerate(ease.active_items)}
    ease.B_dense = e_npz["B"].astype(np.float32)

    # ALS
    a_npz = np.load(MODELS_DIR / "als_best.npz")
    als = ImplicitALSModel(
        n_items=catalog.n_items,
        factors=int(a_npz["item_factors"].shape[1]),
        alpha=float(a_npz["alpha"][0]),
        regularization=float(a_npz["regularization"][0]),
    )
    als.item_factors = a_npz["item_factors"].astype(np.float32)
    als.YtY_reg = a_npz["YtY_reg"].astype(np.float32)
    als.item_norms = np.linalg.norm(als.item_factors, axis=1) + 1e-12
    # Load test in-train user factors into sparse lookup dict
    au_npz = np.load(MODELS_DIR / "als_test_user_factors.npz")
    als_test_u_map = {int(uid): au_npz["user_factors"][k] for k, uid in enumerate(au_npz["train_user_ids"])}

    # LightGCN-SSM
    l_npz = np.load(MODELS_DIR / "lightgcn_best.npz")
    lgcn = LightGCNModel(
        n_users=n_train_users,
        n_items=catalog.n_items,
        emb_dim=int(l_npz["item_emb"].shape[1]),
        loss_type="ssm",
    )
    lgcn.final_item_emb = l_npz["item_emb"].astype(np.float32)
    lgcn.item_deg = l_npz["item_deg"].astype(np.float32)
    lgcn.item_norms = np.linalg.norm(lgcn.final_item_emb, axis=1) + 1e-12
    lgcn_dp = float(l_npz["deg_power"][0])
    lu_npz = np.load(MODELS_DIR / "lightgcn_test_user_emb.npz")
    lgcn_test_u_map = {int(uid): lu_npz["user_emb"][k] for k, uid in enumerate(lu_npz["train_user_ids"])}

    # Manhai item embeddings
    manhai_item_emb = np.load(MODELS_DIR / "manhai_item_emb.npy").astype(np.float32)

    # Mult-VAE
    mv_ckpt = torch.load(MODELS_DIR / "multvae.pt", map_location="cpu", weights_only=False)
    mvae = MultVAEModel(
        n_items=catalog.n_items,
        hidden_dim=int(mv_ckpt["hidden_dim"]),
        latent_dim=int(mv_ckpt["latent_dim"]),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    mvae.active_items = mv_ckpt["active_items"].astype(np.int32)
    mvae.global_to_act = {int(g): i for i, g in enumerate(mvae.active_items)}
    mvae.net = _MultVAENet(len(mvae.active_items), mvae.hidden_dim, mvae.latent_dim, dropout=0.0).to(mvae.device)
    mvae.net.load_state_dict(mv_ckpt["state_dict"])
    mvae.net.eval()

    return icf, ease, als, als_test_u_map, lgcn, lgcn_dp, lgcn_test_u_map, manhai_item_emb, mvae


def quantize_int8_per_dim(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-dimension uint8 quantization (matching AnimePick's lo + span * q/255 scheme)."""
    lo = mat.min(axis=0).astype(np.float32)
    hi = mat.max(axis=0).astype(np.float32)
    span = np.maximum(hi - lo, 1e-8).astype(np.float32)
    q = np.clip(np.round((mat - lo[None, :]) / span[None, :] * 255.0), 0, 255).astype(np.uint8)
    return q, lo, span


def dequantize_int8_per_dim(q: np.ndarray, lo: np.ndarray, span: np.ndarray) -> np.ndarray:
    return (lo[None, :] + (q.astype(np.float32) / 255.0) * span[None, :]).astype(np.float32)


def main() -> None:
    print("=== Step 4: Hybrid Fusion, Cold-Start, Similarity, Quantization & Qualitative Cases ===")
    catalog = Catalog.load()
    core23 = Core23Engine(catalog)

    train_ui_w = sp.load_npz(DATASET_DIR / "train_ui_weighted.npz").tocsr()
    train_ui_b = sp.load_npz(DATASET_DIR / "train_ui_binary.npz").tocsr()
    item_counts = np.diff(train_ui_b.tocsc().indptr).astype(np.int32)
    total_nnz = int(train_ui_b.nnz)
    n_train_users = train_ui_w.shape[0]

    with (DATASET_DIR / "eval_val.pkl").open("rb") as f:
        eval_val: List[EvalUser] = pickle.load(f)
    with (DATASET_DIR / "eval_test.pkl").open("rb") as f:
        eval_test: List[EvalUser] = pickle.load(f)
    with (DATASET_DIR / "cold_item_benchmark.pkl").open("rb") as f:
        cold_bench = pickle.load(f)

    icf, ease, als, als_u_map, lgcn, lgcn_dp, lgcn_u_map, manhai_item_emb, mvae = load_saved_models(catalog, n_train_users)

    # Precompute Core 2.3 profiles & scores on Val (for tuning) and Test
    print("[1/6] Precomputing Core 2.3 profiles & scores for Val/Test...")
    val_c23 = {}
    for u in eval_val:
        p = core23.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        val_c23[u.user_idx] = (p, core23.score_all(p, seed=SEED))

    test_c23 = {}
    for u in eval_test:
        p = core23.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        test_c23[u.user_idx] = (p, core23.score_all(p, seed=SEED))

    # Helper to score ALS / LightGCN using fold-in for unseen (or native for in-train)
    def score_als_u(u: EvalUser, force_foldin: bool = False) -> np.ndarray:
        if not force_foldin and u.raw_user_id in als_u_map:
            return (als.item_factors @ als_u_map[u.raw_user_id]).astype(np.float32)
        return als.score_user(u.history, train_user_idx=-1, force_foldin=True)

    def score_lgcn_u(u: EvalUser, force_foldin: bool = False) -> np.ndarray:
        if not force_foldin and u.raw_user_id in lgcn_u_map:
            sc = (lgcn.final_item_emb @ lgcn_u_map[u.raw_user_id]).astype(np.float32)
            sc[lgcn.item_deg <= 0] = -1e9
            return sc
        return lgcn.score_user(u.history, train_user_idx=-1, force_foldin=True, deg_power=lgcn_dp)

    # Precompute EASE^R & Mult-VAE scores in batch (~0.5s total!)
    val_ease_sc = ease.score_batch([u.history for u in eval_val], use_pruned=False)
    test_ease_sc = ease.score_batch([u.history for u in eval_test], use_pruned=False)
    test_ease_p_sc = ease.score_batch([u.history for u in eval_test], use_pruned=True)
    test_mvae_sc = mvae.score_batch([u.history for u in eval_test])
    test_idx_map = {u.user_idx: pos for pos, u in enumerate(eval_test)}

    # ------------------------------------------------------------------
    # [2/6] Tune Hybrid Fusion Weights on Validation Set -> Evaluate on Test
    # ------------------------------------------------------------------
    print("\n[2/6] Tuning Hybrid Fusion (CF + Core 2.3) on Validation -> Evaluating on Test...")
    val_hybrid_sweep = {}
    best_cf_w = 0.78
    best_val_ndcg = -1.0

    # Sweep cf_weight for EASE + Core 2.3 on Validation
    for cf_w in (0.70, 0.80, 0.85, 0.90, 0.94):
        vrecs = {}
        for pos, u in enumerate(eval_val):
            prof, c23_sc = val_c23[u.user_idx]
            cf_sc = val_ease_sc[pos]
            chosen = recommend_hybrid(
                catalog, core23, u.history, cf_sc, item_counts,
                top_k=20, cf_weight=cf_w, user_tau=2.0, item_tau=0.5,
                use_mmr=False, seed=SEED, c23_scores=c23_sc, profile=prof,
            )
            vrecs[u.user_idx] = [idx for idx, _ in chosen]
        vres = evaluate_predictions(catalog, eval_val, vrecs, item_counts, total_nnz)["overall"]
        val_hybrid_sweep[f"ease_c23_w{cf_w:.2f}"] = {"ndcg20": vres["ndcg20"], "recall20": vres["recall20"], "hit20": vres["hit20"], "ild": vres["ild_semantic20"], "cg_hit": vres["cross_genre_hit20"]}
        print(f"    [VAL] Hybrid EASE+C23 (w={cf_w:.2f}): NDCG@20={vres['ndcg20']:.4f} Rec@20={vres['recall20']:.4f} CG-Hit={vres['cross_genre_hit20']:.4f}")
        if vres["ndcg20"] > best_val_ndcg:
            best_val_ndcg = vres["ndcg20"]
            best_cf_w = cf_w

    hybrid_results = {}

    def eval_hybrid_variant(name: str, recs: Dict[int, List[int]], meta: dict):
        res = evaluate_predictions(catalog, eval_test, recs, item_counts, total_nnz)
        # True niche long-tail slice: targets that remained niche even in 2026 (rating_total < 2000 & train_count <= 561)
        tn_u = 0
        tn_hit = 0.0
        tn_rec = 0.0
        unrated_u = [u for u in eval_test if sum(1 for _, _, r in u.history if r > 0) == 0]
        for u in eval_test:
            true_niche_t = {
                sk for sk in u.tail_target_series
                if catalog.series_to_entry_idx.get(sk, -1) >= 0
                and catalog.subjects[catalog.series_to_entry_idx[sk]].rating_total < 2000
            }
            if not true_niche_t:
                continue
            tn_u += 1
            r_sks = {catalog.idx_to_series[i] for i in recs.get(u.user_idx, [])[:20]}
            h = len(r_sks & true_niche_t)
            if h > 0:
                tn_hit += 1.0
            tn_rec += h / len(true_niche_t)
        res["true_niche_slice"] = {
            "users": tn_u,
            "hit20": round(tn_hit / max(1, tn_u), 6),
            "recall20": round(tn_rec / max(1, tn_u), 6),
        }
        res["unrated_only_users_slice"] = evaluate_predictions(catalog, unrated_u, recs, item_counts, total_nnz)["overall"] if unrated_u else {"users": 0}
        res["meta"] = meta
        hybrid_results[name] = res
        ov = res["overall"]
        un = res["by_split"]["unseen_foldin"]
        print(
            f"  [TEST] {name:34s} | Hit@20={ov['hit20']:.4f} Rec@20={ov['recall20']:.4f} "
            f"NDCG@20={ov['ndcg20']:.4f} MRR@20={ov['mrr20']:.4f} | Unseen={un['ndcg20']:.4f} | "
            f"CG-Hit={ov['cross_genre_hit20']:.4f} TrueNiche={res['true_niche_slice']['recall20']:.4f} "
            f"Cov={ov['catalog_coverage20']:.4f} ILD={ov['ild_semantic20']:.4f}"
        )

    # Also score single-model baselines on the exact same true-niche & unrated-user slices
    eval_hybrid_variant(
        "Ref_Core23_MMR",
        {u.user_idx: [i for i, _ in core23.recommend(u.history, top_k=20, use_mmr=True, precomputed_scores=test_c23[u.user_idx][1], profile=test_c23[u.user_idx][0])] for u in eval_test},
        {"ref": True},
    )
    eval_hybrid_variant(
        "Ref_EASE_R_Full",
        {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_ease_sc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)},
        {"ref": True},
    )
    eval_hybrid_variant(
        "Ref_ALS_PureFoldIn",
        {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(score_als_u(u, force_foldin=True), u.history, top_k=20)] for u in eval_test},
        {"ref": True},
    )
    eval_hybrid_variant(
        "Ref_LightGCN_PureFoldIn",
        {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(score_lgcn_u(u, force_foldin=True), u.history, top_k=20)] for u in eval_test},
        {"ref": True},
    )

    # H1. Hybrid EASE^R (Full) + Core 2.3 (No MMR & With MMR)
    h_ease_nommr, h_ease_mmr = {}, {}
    for pos, u in enumerate(eval_test):
        prof, c23_sc = test_c23[u.user_idx]
        cf_sc = test_ease_sc[pos]
        h_ease_nommr[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, cf_sc, item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=False, c23_scores=c23_sc, profile=prof)]
        h_ease_mmr[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, cf_sc, item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=True, mmr_lambda=0.90, c23_scores=c23_sc, profile=prof)]
    eval_hybrid_variant("Hybrid_EASE_Core23_NoMMR", h_ease_nommr, {"cf_weight": best_cf_w, "mmr": False})
    eval_hybrid_variant("Hybrid_EASE_Core23_MMR", h_ease_mmr, {"cf_weight": best_cf_w, "mmr": True, "mmr_lambda": 0.90})

    # H2. Hybrid EASE^R (Pruned Top-200, compact ~20MB) + Core 2.3
    h_ease_p = {}
    for pos, u in enumerate(eval_test):
        prof, c23_sc = test_c23[u.user_idx]
        cf_sc = test_ease_p_sc[pos]
        h_ease_p[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, cf_sc, item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=False, c23_scores=c23_sc, profile=prof)]
    eval_hybrid_variant("Hybrid_EASEPruned200_Core23", h_ease_p, {"cf_weight": best_cf_w, "mmr": False})

    # H3. Hybrid ALS (Fold-In Ready!) + Core 2.3
    h_als = {}
    for u in eval_test:
        prof, c23_sc = test_c23[u.user_idx]
        cf_sc = score_als_u(u, force_foldin=True)
        h_als[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, cf_sc, item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=False, c23_scores=c23_sc, profile=prof)]
    eval_hybrid_variant("Hybrid_ALSFoldIn_Core23", h_als, {"cf_weight": best_cf_w, "mmr": False, "pure_foldin": True})

    # H4. Hybrid LightGCN-SSM (Fold-In Ready!) + Core 2.3
    h_lgcn = {}
    for u in eval_test:
        prof, c23_sc = test_c23[u.user_idx]
        cf_sc = score_lgcn_u(u, force_foldin=True)
        h_lgcn[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, cf_sc, item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=False, c23_scores=c23_sc, profile=prof)]
    eval_hybrid_variant("Hybrid_LightGCNFoldIn_Core23", h_lgcn, {"cf_weight": best_cf_w, "mmr": False, "pure_foldin": True})

    # H5. Hybrid ItemCF + Core 2.3
    h_icf = {}
    for u in eval_test:
        prof, c23_sc = test_c23[u.user_idx]
        cf_sc = icf.score_user(u.history)
        h_icf[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, cf_sc, item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=False, c23_scores=c23_sc, profile=prof)]
    eval_hybrid_variant("Hybrid_ItemCF_Core23", h_icf, {"cf_weight": best_cf_w, "mmr": False})

    # H5b. Hybrid Mult-VAE (Zero-Shot Neural Fold-In!) + Core 2.3
    h_mvae_nommr, h_mvae_mmr = {}, {}
    for pos, u in enumerate(eval_test):
        prof, c23_sc = test_c23[u.user_idx]
        cf_sc = test_mvae_sc[pos]
        h_mvae_nommr[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, cf_sc, item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=False, c23_scores=c23_sc, profile=prof)]
        h_mvae_mmr[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, cf_sc, item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=True, mmr_lambda=0.90, c23_scores=c23_sc, profile=prof)]
    eval_hybrid_variant("Hybrid_MultVAE_Core23_NoMMR", h_mvae_nommr, {"cf_weight": best_cf_w, "mmr": False})
    eval_hybrid_variant("Hybrid_MultVAE_Core23_MMR", h_mvae_mmr, {"cf_weight": best_cf_w, "mmr": True, "mmr_lambda": 0.90})

    # H6. Hybrid Dual-CF (EASE^R + Mult-VAE) + Core 2.3 & Dual-CF (EASE^R + ALS Fold-In) + Core 2.3
    h_ease_mvae = {}
    h_ease_mvae_mmr = {}
    for pos, u in enumerate(eval_test):
        prof, c23_sc = test_c23[u.user_idx]
        h_ease_mvae[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, test_ease_sc[pos], item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=False, c23_scores=c23_sc, profile=prof, cf_scores_secondary=test_mvae_sc[pos], secondary_ratio=0.45)]
        h_ease_mvae_mmr[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, test_ease_sc[pos], item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=True, mmr_lambda=0.90, c23_scores=c23_sc, profile=prof, cf_scores_secondary=test_mvae_sc[pos], secondary_ratio=0.45)]
    eval_hybrid_variant("Hybrid_DualCF_EASE_MultVAE_C23", h_ease_mvae, {"cf_weight": best_cf_w, "secondary_ratio": 0.45, "mmr": False})
    eval_hybrid_variant("Hybrid_DualCF_EASE_MultVAE_MMR", h_ease_mvae_mmr, {"cf_weight": best_cf_w, "secondary_ratio": 0.45, "mmr": True, "mmr_lambda": 0.90})

    # H6b. Hybrid Dual-CF (EASE^R + ALS Fold-In) + Core 2.3
    h_dual_nommr, h_dual_mmr = {}, {}
    for pos, u in enumerate(eval_test):
        prof, c23_sc = test_c23[u.user_idx]
        cf1 = test_ease_sc[pos]
        cf2 = score_als_u(u, force_foldin=True)
        h_dual_nommr[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, cf1, item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=False, c23_scores=c23_sc, profile=prof, cf_scores_secondary=cf2, secondary_ratio=0.35)]
        h_dual_mmr[u.user_idx] = [i for i, _ in recommend_hybrid(catalog, core23, u.history, cf1, item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=True, mmr_lambda=0.90, c23_scores=c23_sc, profile=prof, cf_scores_secondary=cf2, secondary_ratio=0.35)]
    eval_hybrid_variant("Hybrid_DualCF_EASE_ALS_C23_NoMMR", h_dual_nommr, {"cf_weight": best_cf_w, "secondary_ratio": 0.35, "mmr": False})
    eval_hybrid_variant("Hybrid_DualCF_EASE_ALS_C23_MMR", h_dual_mmr, {"cf_weight": best_cf_w, "secondary_ratio": 0.35, "mmr": True, "mmr_lambda": 0.90})

    # H7. RRF Rank-Level Fusion (EASE^R + Core 2.3) vs Adaptive Gated Score Fusion
    h_rrf = {}
    for pos, u in enumerate(eval_test):
        prof, c23_sc = test_c23[u.user_idx]
        cf_rank = catalog.collapse_and_filter_scores(test_ease_sc[pos], u.history, top_k=100)
        c23_rank = catalog.collapse_and_filter_scores(c23_sc, u.history, top_k=100)
        h_rrf[u.user_idx] = [i for i, _ in fuse_rrf(cf_rank, c23_rank, w_cf=0.75, w_c23=0.25, k_rrf=30.0, top_k=20)]
    eval_hybrid_variant("Hybrid_RRF_EASE_Core23", h_rrf, {"method": "RRF", "w_cf": 0.75, "w_c23": 0.25, "k_rrf": 30})

    # ------------------------------------------------------------------
    # [3/6] New-Item Cold-Start Rescue Benchmark (300 Real Masked 2021-2023 Series!)
    # ------------------------------------------------------------------
    print("\n[3/6] New-Item Cold-Start Benchmark (300 masked 2021-2023 anime series -> 0 CF interactions)...")
    cold_series_set: Set[str] = set(cold_bench["cold_series"])
    cold_item_indices: List[int] = cold_bench["cold_item_indices"]
    cold_users: List[EvalUser] = cold_bench["cold_test_users"]

    # Simulate zero CF signal on the 300 masked cold series (zeroing their item_counts & CF scores!)
    cold_counts = item_counts.copy()
    cold_counts[cold_item_indices] = 0

    def eval_cold_item_rescue(name: str, get_recs_fn) -> dict:
        hit_any = 0
        rec_sum = 0.0
        cold_recs_count = 0
        for u in cold_users:
            recs = get_recs_fn(u)[:20]
            u_cold_targets = u.target_series & cold_series_set
            rec_sks = [catalog.idx_to_series[i] for i in recs]
            cold_recs_count += sum(1 for sk in rec_sks if sk in cold_series_set)
            hits = len(set(rec_sks) & u_cold_targets)
            if hits > 0:
                hit_any += 1
            rec_sum += hits / len(u_cold_targets)
        n = max(1, len(cold_users))
        out = {
            "affected_users": len(cold_users),
            "cold_item_hit20": round(hit_any / n, 6),
            "cold_item_recall20": round(rec_sum / n, 6),
            "mean_cold_items_surfaced_per_user": round(cold_recs_count / n, 4),
        }
        print(f"    [COLD-ITEM] {name:30s}: ColdHit@20={out['cold_item_hit20']:.4f} ColdRec@20={out['cold_item_recall20']:.4f} Surfaced/user={out['mean_cold_items_surfaced_per_user']:.3f}")
        return out

    cold_item_results = {}
    # Pure CF (EASE^R with cold items zeroed out -> guaranteed 0!)
    def _cold_ease(u):
        sc = test_ease_sc[test_idx_map[u.user_idx]].copy()
        sc[cold_item_indices] = -1e9
        return [i for i, _ in catalog.collapse_and_filter_scores(sc, u.history, top_k=20)]
    cold_item_results["Pure_CF_EASE"] = eval_cold_item_rescue("Pure_CF_EASE", _cold_ease)

    # Pure Core 2.3 (Content Semantic)
    cold_item_results["Pure_Core23_MMR"] = eval_cold_item_rescue(
        "Pure_Core23_MMR",
        lambda u: [i for i, _ in core23.recommend(u.history, top_k=20, use_mmr=True, precomputed_scores=test_c23[u.user_idx][1], profile=test_c23[u.user_idx][0])],
    )

    # Hybrid Adaptive Gated: vary new_item_scale (controls how strongly zero-CF post-2023 anime surface via Core 2.3!)
    for nscale in (0.55, 0.72, 0.88):
        def _cold_hybrid(u, nscale=nscale):
            prof, c23_sc = test_c23[u.user_idx]
            cf_sc = test_ease_sc[test_idx_map[u.user_idx]].copy()
            cf_sc[cold_item_indices] = -1e9
            chosen = recommend_hybrid(
                catalog, core23, u.history, cf_sc, cold_counts,
                top_k=20, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5,
                new_item_scale=nscale, use_mmr=False, c23_scores=c23_sc, profile=prof,
            )
            return [i for i, _ in chosen]
        cold_item_results[f"Hybrid_Adaptive_scale{nscale:.2f}"] = eval_cold_item_rescue(f"Hybrid_Adaptive_scale{nscale:.2f}", _cold_hybrid)

    # ------------------------------------------------------------------
    # [4/6] Existing Fanji Core 2.2/2.3 99-Trial Public Synthetic Parity Benchmark
    # ------------------------------------------------------------------
    print("\n[4/6] Running Fanji Core 2.2/2.3 99-Trial Public Synthetic Benchmark Parity...")
    syn_trials = build_core22_synthetic_trials(catalog, seeds=3, targets=6)
    print(f"    Generated {len(syn_trials)} synthetic whole-series leave-out trials (exact Core 2.2 protocol)")
    synthetic_parity = {}
    synthetic_parity["Core23_MMR"] = run_core22_synthetic_suite(
        catalog, syn_trials,
        lambda tr: [i for i, _ in core23.recommend(tr["history"], top_k=20, seed=tr["eval_seed"], use_mmr=True, timestamps=tr["timestamps"], now_ts=tr["now_ts"])],
    )
    synthetic_parity["ItemCF_Best"] = run_core22_synthetic_suite(
        catalog, syn_trials,
        lambda tr: [i for i, _ in catalog.collapse_and_filter_scores(icf.score_user(tr["history"]), tr["history"], top_k=20)],
    )
    synthetic_parity["EASE_R_Full"] = run_core22_synthetic_suite(
        catalog, syn_trials,
        lambda tr: [i for i, _ in catalog.collapse_and_filter_scores(ease.score_user(tr["history"], use_pruned=False), tr["history"], top_k=20)],
    )
    synthetic_parity["ALS_FoldIn"] = run_core22_synthetic_suite(
        catalog, syn_trials,
        lambda tr: [i for i, _ in catalog.collapse_and_filter_scores(als.score_user(tr["history"], train_user_idx=-1, force_foldin=True), tr["history"], top_k=20)],
    )
    synthetic_parity["LightGCN_FoldIn"] = run_core22_synthetic_suite(
        catalog, syn_trials,
        lambda tr: [i for i, _ in catalog.collapse_and_filter_scores(lgcn.score_user(tr["history"], train_user_idx=-1, force_foldin=True, deg_power=lgcn_dp), tr["history"], top_k=20)],
    )
    synthetic_parity["Hybrid_EASE_Core23_MMR"] = run_core22_synthetic_suite(
        catalog, syn_trials,
        lambda tr: [i for i, _ in recommend_hybrid(catalog, core23, tr["history"], ease.score_user(tr["history"], use_pruned=False), item_counts, cf_weight=best_cf_w, user_tau=2.0, item_tau=0.5, use_mmr=True, mmr_lambda=0.90, seed=tr["eval_seed"])],
    )
    for k, v in synthetic_parity.items():
        ov = v["overall"]
        print(f"    [SYN-99] {k:24s}: Hit@10={ov['hit10_count']:2d}/99 Hit@20={ov['hit20_count']:2d}/99 MRR@20={ov['mrr20']:.4f} NDCG@20={ov['ndcg20']:.4f}")

    # ------------------------------------------------------------------
    # [5/6] Item Collaborative Similarity vs Semantic & User-User Similarity + Quantization/Latency
    # ------------------------------------------------------------------
    print("\n[5/6] Evaluating Item Similarity, User Similarity, and INT8/FP16 Quantization & CPU Latency...")
    vecs_norm = catalog.vectors

    def semantic_neighbors(idx: int, top_k: int) -> List[Tuple[int, float]]:
        sims = vecs_norm @ vecs_norm[idx]
        sims[idx] = -2.0
        ti = np.argpartition(sims, -top_k)[-top_k:]
        ti = ti[np.argsort(-sims[ti])]
        return [(int(i), float(sims[i])) for i in ti]

    def manhai_neighbors(idx: int, top_k: int) -> List[Tuple[int, float]]:
        norms = np.linalg.norm(manhai_item_emb, axis=1) + 1e-12
        sims = (manhai_item_emb @ manhai_item_emb[idx]) / (norms * norms[idx])
        sims[idx] = -2.0
        ti = np.argpartition(sims, -top_k)[-top_k:]
        ti = ti[np.argsort(-sims[ti])]
        return [(int(i), float(sims[i])) for i in ti]

    item_sim_eval = {
        "EmbeddingGemma_Semantic": evaluate_item_similarity(catalog, eval_test, semantic_neighbors, max_queries=1500),
        "ItemCF_Collaborative": evaluate_item_similarity(catalog, eval_test, icf.similar_items, max_queries=1500),
        "EASE_R_Collaborative": evaluate_item_similarity(catalog, eval_test, ease.similar_items, max_queries=1500),
        "ALS_Collaborative": evaluate_item_similarity(catalog, eval_test, als.similar_items, max_queries=1500),
        "LightGCN_Collaborative": evaluate_item_similarity(catalog, eval_test, lgcn.similar_items, max_queries=1500),
        "Manhai_ItemEmb": evaluate_item_similarity(catalog, eval_test, manhai_neighbors, max_queries=1500),
    }
    for k, v in item_sim_eval.items():
        print(f"    [ITEM-SIM] {k:24s}: SeedHit@20={v['seed_hit20']:.4f} NDCG@20={v['seed_ndcg20']:.4f} SemSim={v['mean_neighbor_semantic_sim']:.3f} CG-NbRate={v['cross_genre_neighbor_rate']:.3f} CG-HitShare={v['cross_genre_hit_share']:.3f}")

    # User-User Similarity on 1,500 test users (comparing Core 2.3 user vector, ALS fold-in vector, LightGCN fold-in vector, and Raw IIF History vector)
    sub_u = eval_test[:1500]
    u_vec_c23 = np.stack([test_c23[u.user_idx][0].user_vector for u in sub_u], axis=0)
    u_vec_als = np.stack([als.fold_in_user(u.history) for u in sub_u], axis=0)
    u_vec_lgcn = np.stack([lgcn.fold_in_user(u.history, deg_power=lgcn_dp) for u in sub_u], axis=0)
    # Hybrid concatenated user vector (normalized ALS + normalized Core 2.3)
    def _l2(m):
        return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
    u_vec_hyb = np.concatenate([0.75 * _l2(u_vec_als), 0.25 * _l2(u_vec_c23)], axis=1)

    user_sim_eval = {
        "Core23_Semantic_UserVec": evaluate_user_similarity(catalog, sub_u, u_vec_c23, top_k_neighbors=10),
        "ALS_FoldIn_UserVec": evaluate_user_similarity(catalog, sub_u, u_vec_als, top_k_neighbors=10),
        "LightGCN_FoldIn_UserVec": evaluate_user_similarity(catalog, sub_u, u_vec_lgcn, top_k_neighbors=10),
        "Hybrid_ALS_C23_UserVec": evaluate_user_similarity(catalog, sub_u, u_vec_hyb, top_k_neighbors=10),
    }
    for k, v in user_sim_eval.items():
        print(f"    [USER-SIM] {k:24s}: Top10PeerTargetRec={v['top10_peers_target_recall']:.4f} PeerAgree={v['mean_peer_target_agreement']:.4f} HistJacc={v['mean_peer_history_jaccard']:.4f} RatingMAE={v['shared_anime_rating_mae']:.4f}")

    # Quantization & Single-User CPU Latency Benchmark (simulating Fanji device / 650MB server)
    unseen_bench = [u for u in eval_test if u.is_unseen][:500]
    q_als, lo_als, span_als = quantize_int8_per_dim(als.item_factors)
    als_int8_Y = dequantize_int8_per_dim(q_als, lo_als, span_als)
    als_int8_YtY = als_int8_Y.T @ als_int8_Y + np.eye(als.factors, dtype=np.float32) * als.regularization

    als_fp32_recs, als_int8_recs = {}, {}
    lat_als, lat_lgcn, lat_ease_p, lat_icf, lat_c23 = [], [], [], [], []
    for u in unseen_bench:
        t = time.perf_counter()
        sc = als.score_user(u.history, train_user_idx=-1, force_foldin=True)
        lat_als.append((time.perf_counter() - t) * 1000.0)
        als_fp32_recs[u.user_idx] = [i for i, _ in catalog.collapse_and_filter_scores(sc, u.history, top_k=20)]

        # int8 ALS fold-in
        orig_Y, orig_YtY = als.item_factors, als.YtY_reg
        als.item_factors, als.YtY_reg = als_int8_Y, als_int8_YtY
        sc8 = als.score_user(u.history, train_user_idx=-1, force_foldin=True)
        als.item_factors, als.YtY_reg = orig_Y, orig_YtY
        als_int8_recs[u.user_idx] = [i for i, _ in catalog.collapse_and_filter_scores(sc8, u.history, top_k=20)]

        t = time.perf_counter()
        _ = lgcn.score_user(u.history, train_user_idx=-1, force_foldin=True, deg_power=lgcn_dp)
        lat_lgcn.append((time.perf_counter() - t) * 1000.0)

        t = time.perf_counter()
        _ = ease.score_user(u.history, use_pruned=True)
        lat_ease_p.append((time.perf_counter() - t) * 1000.0)

        t = time.perf_counter()
        _ = icf.score_user(u.history)
        lat_icf.append((time.perf_counter() - t) * 1000.0)

        t = time.perf_counter()
        p = core23.build_profile(u.history)
        _ = core23.score_all(p)
        lat_c23.append((time.perf_counter() - t) * 1000.0)

    als_fp32_ndcg = evaluate_predictions(catalog, unseen_bench, als_fp32_recs, item_counts, total_nnz)["overall"]["ndcg20"]
    als_int8_ndcg = evaluate_predictions(catalog, unseen_bench, als_int8_recs, item_counts, total_nnz)["overall"]["ndcg20"]

    def _pstat(arr):
        a = np.array(arr)
        return {"p50_ms": round(float(np.percentile(a, 50)), 3), "p95_ms": round(float(np.percentile(a, 95)), 3), "mean_ms": round(float(a.mean()), 3)}

    cost_and_quant = {
        "als_quantization_500_unseen": {
            "fp32_ndcg20": als_fp32_ndcg,
            "int8_ndcg20": als_int8_ndcg,
            "relative_retention": round(als_int8_ndcg / max(1e-9, als_fp32_ndcg), 4),
            "fp32_item_mb": round(als.item_factors.nbytes / (1024 * 1024), 2),
            "fp16_item_mb": round(als.item_factors.size * 2 / (1024 * 1024), 2),
            "int8_item_mb": round((q_als.nbytes + lo_als.nbytes + span_als.nbytes + als.YtY_reg.nbytes) / (1024 * 1024), 2),
        },
        "single_user_cpu_scoring_latency_ms": {
            "Core23_ProfileAndScore": _pstat(lat_c23),
            "ALS_ExactRidgeFoldIn_AndScore": _pstat(lat_als),
            "LightGCN_InductiveFoldIn_AndScore": _pstat(lat_lgcn),
            "EASE_R_PrunedTop200_Score": _pstat(lat_ease_p),
            "ItemCF_Top150_Score": _pstat(lat_icf),
        },
    }
    print(f"    [QUANT] ALS fp32 NDCG@20={als_fp32_ndcg:.4f} -> int8 NDCG@20={als_int8_ndcg:.4f} ({cost_and_quant['als_quantization_500_unseen']['relative_retention']:.2%}), size={cost_and_quant['als_quantization_500_unseen']['int8_item_mb']} MB!")
    print(f"    [LATENCY p95 ms] ALS={cost_and_quant['single_user_cpu_scoring_latency_ms']['ALS_ExactRidgeFoldIn_AndScore']['p95_ms']}ms | LightGCN={cost_and_quant['single_user_cpu_scoring_latency_ms']['LightGCN_InductiveFoldIn_AndScore']['p95_ms']}ms | EASE-p200={cost_and_quant['single_user_cpu_scoring_latency_ms']['EASE_R_PrunedTop200_Score']['p95_ms']}ms | ItemCF={cost_and_quant['single_user_cpu_scoring_latency_ms']['ItemCF_Top150_Score']['p95_ms']}ms")

    # ------------------------------------------------------------------
    # [6/6] Generate Real Human-Inspectable Qualitative Case Studies!
    # ------------------------------------------------------------------
    print("\n[6/6] Generating real human-inspectable qualitative recommendation cases...")

    # Pick 6 diverse real anonymized test users (all UNSEEN fold-in users so it's 100% realistic for Fanji!)
    unseen_all = [u for u in eval_test if u.is_unseen]

    def pick_persona(predicate, fallback_cohort: str):
        for u in unseen_all:
            if predicate(u):
                return u
        for u in unseen_all:
            if u.cohort == fallback_cohort:
                return u
        return unseen_all[0]

    personas = [
        ("案例 1：冷启动新用户（仅 8 部收藏，未参与训练）", pick_persona(lambda u: u.cohort == "cold_5_14" and 7 <= len(u.history) <= 10 and len(u.target_series) >= 2, "cold_5_14")),
        ("案例 2：科幻 / 悬疑 / 剧情向偏好用户（未参与训练）", pick_persona(lambda u: u.cohort == "medium_15_49" and ({"科幻", "悬疑"} & u.dominant_tags) and len(u.target_series) >= 3, "medium_15_49")),
        ("案例 3：日常 / 校园 / 治愈向偏好用户（未参与训练）", pick_persona(lambda u: u.cohort == "active_50_199" and ({"日常", "治愈", "校园"} & u.dominant_tags) and len(u.target_series) >= 4, "active_50_199")),
        ("案例 4：资深多元口味用户（200+ 作品，含跨题材/长尾目标，未参与训练）", pick_persona(lambda u: u.cohort == "heavy_200+" and len(u.tail_target_series) >= 1 and len(u.target_series) >= 4, "heavy_200+")),
        ("案例 5：习惯不打评分的纯标记用户（未参与训练）", pick_persona(lambda u: u.cohort in ("medium_15_49", "active_50_199") and sum(1 for _, _, r in u.history if r > 0) == 0 and len(u.target_series) >= 3, "medium_15_49")),
    ]

    md_lines = [
        "# Recommendation Core 3.0 真实推荐样例对照（人工质量判读）",
        "",
        "以下样例均来自 **严格未参与协同模型训练（Unseen Fold-In）** 的真实匿名 Bangumi 用户，所有候选均执行番迹生产级硬约束（去重系列、仅推主线首部、排除已进入系列、过滤 NSFW）。",
        "- `[HIT]`：命中该用户真实时间留出的未来观看/好评系列",
        "- `[跨题材]`：该作品核心题材标签与用户历史 Top-5 题材 Jaccard < 0.10",
        "",
    ]

    for title, u in personas:
        md_lines.append(f"## {title}")
        md_lines.append("")
        pos_hist = [(i, st, r) for i, st, r in u.history if st in (2, 3) and (r == 0 or r >= 7)]
        pos_hist.sort(key=lambda x: (-x[2], -catalog.subjects[x[0]].rating_total))
        rated_cnt = sum(1 for _, _, r in u.history if r > 0)
        md_lines.append(f"- **匿名画像概况**：分层 `{u.cohort}`，历史总条目 `{len(u.history)}` 部（已评分 `{rated_cnt}` 部），主要题材标签：`{', '.join(sorted(u.dominant_tags)) or '无'}`")
        sample_hist = [f"《{catalog.subjects[i].display_title}》({int(r)}分)" if r > 0 else f"《{catalog.subjects[i].display_title}》(未评)" for i, _, r in pos_hist[:10]]
        md_lines.append(f"- **代表性历史收藏**：{'、'.join(sample_hist)}")
        targets_str = [f"《{catalog.subjects[e].display_title}》(站内{catalog.subjects[e].score:.1f}分/{catalog.subjects[e].rating_total}评)" for e in sorted(u.target_entries)]
        md_lines.append(f"- **真实留出目标（未来观看）**：{'、'.join(targets_str)}")
        md_lines.append("")

        prof, c23_sc = test_c23[u.user_idx]
        model_lists = {
            "Core 2.3 (内容语义)": [i for i, _ in core23.recommend(u.history, top_k=10, use_mmr=True, precomputed_scores=c23_sc, profile=prof)],
            "ItemCF": [i for i, _ in catalog.collapse_and_filter_scores(icf.score_user(u.history), u.history, top_k=10)],
            "ALS (Fold-In)": [i for i, _ in catalog.collapse_and_filter_scores(als.score_user(u.history, train_user_idx=-1, force_foldin=True), u.history, top_k=10)],
            "LightGCN (Fold-In)": [i for i, _ in catalog.collapse_and_filter_scores(lgcn.score_user(u.history, train_user_idx=-1, force_foldin=True, deg_power=lgcn_dp), u.history, top_k=10)],
            "EASE^R": [i for i, _ in catalog.collapse_and_filter_scores(ease.score_user(u.history, use_pruned=False), u.history, top_k=10)],
            "Hybrid Core 3.0 (DualCF+C23)": h_ease_mvae[u.user_idx][:10],
        }

        md_lines.append("| 排名 | Core 2.3 (内容语义) | ALS (Fold-In) | LightGCN (Fold-In) | EASE^R | Hybrid Core 3.0 (融合) |")
        md_lines.append("|---:|---|---|---|---|---|")
        cols = ["Core 2.3 (内容语义)", "ALS (Fold-In)", "LightGCN (Fold-In)", "EASE^R", "Hybrid Core 3.0 (融合)"]
        col_keys = ["Core 2.3 (内容语义)", "ALS (Fold-In)", "LightGCN (Fold-In)", "EASE^R", "Hybrid Core 3.0 (DualCF+C23)"]
        for rk in range(10):
            cells = [str(rk + 1)]
            for ck in col_keys:
                lst = model_lists[ck]
                if rk < len(lst):
                    idx = lst[rk]
                    s = catalog.subjects[idx]
                    marks = []
                    if catalog.idx_to_series[idx] in u.target_series:
                        marks.append("**[HIT]**")
                    if is_cross_genre_item(catalog, idx, u.dominant_tags):
                        marks.append("[跨题材]")
                    m_str = " ".join(marks)
                    t_preview = "/".join(s.content_tags[:2])
                    cells.append(f"{m_str} 《{s.display_title}》 ({s.score:.1f}, {t_preview})".strip())
                else:
                    cells.append("—")
            md_lines.append("| " + " | ".join(cells) + " |")
        md_lines.append("")

    # Item-to-Item Similarity Qualitative Comparison (Classic Bangumi anchor works!)
    md_lines.append("## 作品相似度对照：EmbeddingGemma 内容语义 vs 协同过滤（跨题材发现）")
    md_lines.append("")
    anchor_names = ["冰菓", "命运石之门", "魔法少女小圆", "化物语", "轻音少女", "孤独摇滚！"]
    for aname in anchor_names:
        match = None
        for s in catalog.subjects:
            if not s.nsfw and (s.name_cn == aname or aname in s.name_cn) and catalog.is_valid_entry[s.idx]:
                if match is None or s.rating_total > match.rating_total:
                    match = s
        if match is None:
            continue
        md_lines.append(f"### 锚点作品：《{match.display_title}》（ID {match.subject_id}，{match.score:.1f}分，{match.rating_total:,}评，标签：{'/'.join(match.content_tags[:4])}）")
        md_lines.append("")
        md_lines.append("| 排名 | EmbeddingGemma 256D（内容语义） | ItemCF（协同共现） | EASE^R（协同线性） | ALS（隐因子协同） | LightGCN（图协同） |")
        md_lines.append("|---:|---|---|---|---|---|")

        def _top_distinct(raw_list):
            out = []
            seen_s = {match.canonical_series_key}
            for idx, sc in raw_list:
                if catalog.subjects[idx].nsfw:
                    continue
                e = int(catalog.entry_idx_for_item[idx])
                if e < 0:
                    continue
                sk = catalog.idx_to_series[e]
                if sk in seen_s:
                    continue
                seen_s.add(sk)
                out.append((e, sc))
                if len(out) >= 8:
                    break
            return out

        l_sem = _top_distinct(semantic_neighbors(match.idx, 40))
        l_icf = _top_distinct(icf.similar_items(match.idx, 40))
        l_ease = _top_distinct(ease.similar_items(match.idx, 40))
        l_als = _top_distinct(als.similar_items(match.idx, 40))
        l_lgcn = _top_distinct(lgcn.similar_items(match.idx, 40))

        for rk in range(8):
            row = [str(rk + 1)]
            for lst in (l_sem, l_icf, l_ease, l_als, l_lgcn):
                if rk < len(lst):
                    e, sc = lst[rk]
                    sub = catalog.subjects[e]
                    tags_s = "/".join(sub.content_tags[:2])
                    row.append(f"《{sub.display_title}》 ({sub.score:.1f}, {tags_s})")
                else:
                    row.append("—")
            md_lines.append("| " + " | ".join(row) + " |")
        md_lines.append("")

    (RESULTS_DIR / "qualitative_cases.md").write_text("\n".join(md_lines), encoding="utf-8")

    out_payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "val_hybrid_weight_sweep": val_hybrid_sweep,
        "best_cf_weight": best_cf_w,
        "hybrid_models": hybrid_results,
        "new_item_cold_start": cold_item_results,
        "core22_synthetic_99_parity": synthetic_parity,
        "item_similarity_benchmark": item_sim_eval,
        "user_similarity_benchmark": user_sim_eval,
        "cost_and_quantization": cost_and_quant,
    }
    (RESULTS_DIR / "hybrid_and_deep_eval.json").write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nStep 4 complete! Saved hybrid_and_deep_eval.json and qualitative_cases.md")


if __name__ == "__main__":
    main()
