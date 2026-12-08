"""Step 2: Run Core 2.3 baseline and train/evaluate all collaborative filtering & neural models.

Models evaluated under IDENTICAL catalog, split, candidate filtering, and franchise collapse rules:
  1. Popularity (Bayesian Quality baseline)
  2. Core 2.3 (Content Semantic — EmbeddingGemma 256D + Multi-Cluster + Metadata, with & without MMR)
  3. ItemCF (Validation ablation: Raw Cosine vs IUF+Shrinkage+Alpha dampening -> best evaluated on Test)
  4. EASE^R (Closed-form regularized linear item-item on RTX 5070 GPU; Validation lambda sweep -> Test, full & top-200 pruned)
  5. UserCF (Cosine + IIF, K=100, power=1.5; both in-train and unseen fold-in)
  6. Implicit ALS (GPU Cholesky WALS on RTX 5070; Val tuning -> Test, native factors + exact ridge fold-in)
  7. Manhai-Deep MSE (Faithful PyTorch reproduction of windrises/recommendation bgm-deep.py: rating RMSE/MAE + Top-20 raw & min-rating-filtered + item-emb cosine fold-in)
  8. Mult-VAE (Modern neural collaborative autoencoder fixing MSE bias & enabling zero-shot fold-in)
  9. LightGCN-BPR & LightGCN-SSM (GPU sparse bipartite graph convolution on RTX 5070; native & inductive 1-hop fold-in)

Saves all benchmark JSONs to research/recommendation-core-v3/results/model_benchmark.json
and trained model checkpoints/artifacts to _rec_v3_work/models/ for Step 3 (Hybrid + Qualitative + Cost).
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from .catalog import Catalog
from .config import DATASET_DIR, MODELS_DIR, RESULTS_DIR, SEED
from .core23_baseline import Core23Engine
from .evaluator import EvalUser, evaluate_predictions
from .models.als_model import ImplicitALSModel
from .models.cf_neighborhood import EASERModel, ItemCFModel, UserCFModel
from .models.lightgcn_model import LightGCNModel
from .models.manhai_neural import ManhaiDeepMSEModel, MultVAEModel


def load_dataset():
    catalog = Catalog.load()
    train_ui_w = sp.load_npz(DATASET_DIR / "train_ui_weighted.npz").tocsr()
    train_ui_b = sp.load_npz(DATASET_DIR / "train_ui_binary.npz").tocsr()
    exp_npz = np.load(DATASET_DIR / "explicit_ratings.npz")
    with (DATASET_DIR / "eval_val.pkl").open("rb") as f:
        eval_val: List[EvalUser] = pickle.load(f)
    with (DATASET_DIR / "eval_test.pkl").open("rb") as f:
        eval_test: List[EvalUser] = pickle.load(f)
    item_counts = np.diff(train_ui_b.tocsc().indptr).astype(np.int32)
    total_nnz = int(train_ui_b.nnz)
    return catalog, train_ui_w, train_ui_b, exp_npz, eval_val, eval_test, item_counts, total_nnz


def score_and_collapse(
    catalog: Catalog,
    users: List[EvalUser],
    score_fn,
    top_k: int = 20,
) -> Tuple[Dict[int, List[int]], float]:
    """Run score_fn(u) -> (n_items,) for each user, collapse franchises, and measure mean latency ms."""
    recs: Dict[int, List[int]] = {}
    t0 = time.perf_counter()
    for u in users:
        sc = score_fn(u)
        chosen = catalog.collapse_and_filter_scores(sc, u.history, top_k=top_k, exclude_wish=True)
        recs[u.user_idx] = [idx for idx, _ in chosen]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(users))
    return recs, elapsed_ms


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Recommendation Core 3.0 Model Benchmark (device={device}) ===")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")

    catalog, train_ui_w, train_ui_b, exp_npz, eval_val, eval_test, item_counts, total_nnz = load_dataset()
    n_train_users, n_items = train_ui_w.shape
    print(f"  Dataset: {n_train_users:,} train users x {n_items:,} items ({train_ui_w.nnz:,} nnz)")
    print(f"  Val: {len(eval_val):,} users | Test: {len(eval_test):,} users")

    results: Dict[str, dict] = {}
    ablations: Dict[str, dict] = {}

    def record_model(name: str, eval_res: dict, extra: dict):
        entry = dict(eval_res)
        entry["meta"] = extra
        results[name] = entry
        ov = eval_res["overall"]
        sp_in = eval_res["by_split"]["in_train"]
        sp_un = eval_res["by_split"]["unseen_foldin"]
        print(
            f"  [TEST] {name:28s} | Hit@20={ov['hit20']:.4f} Rec@20={ov['recall20']:.4f} "
            f"NDCG@20={ov['ndcg20']:.4f} MRR@20={ov['mrr20']:.4f} | "
            f"InTr={sp_in['ndcg20']:.4f} Unseen={sp_un['ndcg20']:.4f} | "
            f"CG-Hit={ov['cross_genre_hit20']:.4f} TailRec={ov['long_tail_recall20']:.4f} "
            f"Cov={ov['catalog_coverage20']:.4f} ILD={ov['ild_semantic20']:.4f}"
        )

    # ------------------------------------------------------------------
    # 1. Popularity / Bayesian Quality Baseline
    # ------------------------------------------------------------------
    print("\n[1/8] Popularity & Bayesian Quality Baselines...")
    pop_scores = catalog.log_pop * catalog.bayes_qualities
    pop_recs, pop_ms = score_and_collapse(catalog, eval_test, lambda u: pop_scores)
    record_model(
        "Popularity_Quality",
        evaluate_predictions(catalog, eval_test, pop_recs, item_counts, total_nnz),
        {"train_time_sec": 0.0, "storage_mb": 0.12, "infer_ms_per_user": round(pop_ms, 3), "supports_foldin": True},
    )

    # ------------------------------------------------------------------
    # 2. Fanji Core 2.3 (Content Semantic — EmbeddingGemma 256D)
    # ------------------------------------------------------------------
    print("\n[2/8] Fanji Core 2.3 (EmbeddingGemma 256D Content Semantic)...")
    core23 = Core23Engine(catalog)

    # Cache Core 2.3 scores for Val & Test so Step 3 (Hybrid) runs instantaneously!
    t0 = time.perf_counter()
    c23_test_recs_mmr: Dict[int, List[int]] = {}
    c23_test_recs_nommr: Dict[int, List[int]] = {}
    c23_test_profiles = {}
    for u in eval_test:
        prof = core23.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        sc = core23.score_all(prof, seed=SEED)
        c23_test_profiles[u.user_idx] = prof.user_vector
        c23_test_recs_nommr[u.user_idx] = [i for i, _ in core23.recommend(u.history, top_k=20, use_mmr=False, precomputed_scores=sc, profile=prof)]
        c23_test_recs_mmr[u.user_idx] = [i for i, _ in core23.recommend(u.history, top_k=20, use_mmr=True, precomputed_scores=sc, profile=prof)]
    c23_ms = (time.perf_counter() - t0) * 1000.0 / len(eval_test)

    # Storage of EmbeddingGemma 256D float32 vectors (31,483 x 256 x 4 bytes = 32.24 MB; float16 = 16.12 MB)
    c23_storage_mb = round(catalog.vectors.nbytes / (1024 * 1024), 2)
    record_model(
        "Core23_Semantic_NoMMR",
        evaluate_predictions(catalog, eval_test, c23_test_recs_nommr, item_counts, total_nnz),
        {"train_time_sec": 0.0, "storage_mb": c23_storage_mb, "infer_ms_per_user": round(c23_ms * 0.5, 3), "supports_foldin": True},
    )
    record_model(
        "Core23_Semantic_MMR",
        evaluate_predictions(catalog, eval_test, c23_test_recs_mmr, item_counts, total_nnz),
        {"train_time_sec": 0.0, "storage_mb": c23_storage_mb, "infer_ms_per_user": round(c23_ms, 3), "supports_foldin": True},
    )

    # ------------------------------------------------------------------
    # 3. ItemCF (Validation ablation: Raw Cosine vs IUF + Shrinkage + Alpha)
    # ------------------------------------------------------------------
    print("\n[3/8] Training & tuning ItemCF on Validation...")
    itemcf_configs = [
        ("cos_raw", dict(use_iuf=False, alpha=0.5, shrinkage=0.0, top_k_neighbors=100)),
        ("iuf_sym_s10", dict(use_iuf=True, alpha=0.5, shrinkage=10.0, top_k_neighbors=150)),
        ("iuf_asym0.35_s10", dict(use_iuf=True, alpha=0.35, shrinkage=10.0, top_k_neighbors=150)),
        ("iuf_asym0.65_s20", dict(use_iuf=True, alpha=0.65, shrinkage=20.0, top_k_neighbors=150)),
    ]
    best_itemcf = None
    best_itemcf_ndcg = -1.0
    best_itemcf_name = ""
    itemcf_val_log = {}

    for cname, cfg in itemcf_configs:
        m = ItemCFModel(n_items=n_items, device=device, **cfg).fit(train_ui_w)
        val_recs, _ = score_and_collapse(catalog, eval_val, lambda u, m=m: m.score_user(u.history))
        vres = evaluate_predictions(catalog, eval_val, val_recs, item_counts, total_nnz)["overall"]
        itemcf_val_log[cname] = {"ndcg20": vres["ndcg20"], "recall20": vres["recall20"], "hit20": vres["hit20"], "cov20": vres["catalog_coverage20"], "train_sec": round(m.train_time_sec, 2)}
        print(f"    [VAL] ItemCF/{cname:18s}: NDCG@20={vres['ndcg20']:.4f} Rec@20={vres['recall20']:.4f} Cov={vres['catalog_coverage20']:.4f} ({m.train_time_sec:.1f}s)")
        if vres["ndcg20"] > best_itemcf_ndcg:
            best_itemcf_ndcg = vres["ndcg20"]
            best_itemcf = m
            best_itemcf_name = cname

    ablations["ItemCF"] = itemcf_val_log
    icf_recs, icf_ms = score_and_collapse(catalog, eval_test, lambda u: best_itemcf.score_user(u.history))
    record_model(
        "ItemCF_Best",
        evaluate_predictions(catalog, eval_test, icf_recs, item_counts, total_nnz),
        {
            "best_config": best_itemcf_name,
            "train_time_sec": round(best_itemcf.train_time_sec, 2),
            "storage_mb": round(best_itemcf.storage_bytes() / (1024 * 1024), 2),
            "infer_ms_per_user": round(icf_ms, 3),
            "supports_foldin": True,
        },
    )
    sp.save_npz(MODELS_DIR / "itemcf_sim.npz", best_itemcf.sim_matrix)

    # ------------------------------------------------------------------
    # 4. EASE^R (Closed-Form Regularized Item-Item on RTX 5070 GPU)
    # ------------------------------------------------------------------
    print("\n[4/8] Training & tuning EASE^R (GPU Cholesky) on Validation...")
    ease_val_log = {}
    best_ease = None
    best_ease_ndcg = -1.0
    best_ease_lam = 500.0
    for lam in (300.0, 800.0, 2000.0):
        m = EASERModel(n_items=n_items, reg_lambda=lam, min_item_interactions=10, top_k_prune=200, device=device).fit(train_ui_w)
        val_sc = m.score_batch([u.history for u in eval_val], use_pruned=False)
        val_recs = {u.user_idx: [idx for idx, _ in catalog.collapse_and_filter_scores(val_sc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_val)}
        vres = evaluate_predictions(catalog, eval_val, val_recs, item_counts, total_nnz)["overall"]
        ease_val_log[str(int(lam))] = {"ndcg20": vres["ndcg20"], "recall20": vres["recall20"], "hit20": vres["hit20"], "cov20": vres["catalog_coverage20"], "train_sec": round(m.train_time_sec, 2)}
        print(f"    [VAL] EASE^R(lam={int(lam):4d}): NDCG@20={vres['ndcg20']:.4f} Rec@20={vres['recall20']:.4f} Cov={vres['catalog_coverage20']:.4f} ({m.train_time_sec:.1f}s)")
        if vres["ndcg20"] > best_ease_ndcg:
            best_ease_ndcg = vres["ndcg20"]
            best_ease = m
            best_ease_lam = lam
        else:
            del m

    ablations["EASE_R"] = ease_val_log
    t0 = time.perf_counter()
    ease_sc_full = best_ease.score_batch([u.history for u in eval_test], use_pruned=False)
    ease_recs = {u.user_idx: [idx for idx, _ in catalog.collapse_and_filter_scores(ease_sc_full[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    ease_ms = (time.perf_counter() - t0) * 1000.0 / len(eval_test)
    del ease_sc_full
    record_model(
        "EASE_R_Full",
        evaluate_predictions(catalog, eval_test, ease_recs, item_counts, total_nnz),
        {
            "best_lambda": best_ease_lam,
            "active_items": int(len(best_ease.active_items)),
            "train_time_sec": round(best_ease.train_time_sec, 2),
            "storage_mb": round(best_ease.storage_bytes(pruned=False) / (1024 * 1024), 2),
            "infer_ms_per_user": round(ease_ms, 3),
            "supports_foldin": True,
        },
    )
    t0 = time.perf_counter()
    ease_sc_p = best_ease.score_batch([u.history for u in eval_test], use_pruned=True)
    ease_pruned_recs = {u.user_idx: [idx for idx, _ in catalog.collapse_and_filter_scores(ease_sc_p[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    ease_p_ms = (time.perf_counter() - t0) * 1000.0 / len(eval_test)
    del ease_sc_p
    record_model(
        "EASE_R_PrunedTop200",
        evaluate_predictions(catalog, eval_test, ease_pruned_recs, item_counts, total_nnz),
        {
            "best_lambda": best_ease_lam,
            "train_time_sec": round(best_ease.train_time_sec, 2),
            "storage_mb": round(best_ease.storage_bytes(pruned=True) / (1024 * 1024), 2),
            "infer_ms_per_user": round(ease_p_ms, 3),
            "supports_foldin": True,
        },
    )
    # Save EASE^R artifacts (active_items + B_sparse + B_dense fp16 for Step 3)
    sp.save_npz(MODELS_DIR / "ease_sparse.npz", best_ease.B_sparse)
    np.savez(MODELS_DIR / "ease_dense_fp16.npz", active_items=best_ease.active_items, B=best_ease.B_dense.astype(np.float16))
    del best_ease

    # ------------------------------------------------------------------
    # 5. UserCF (Cosine + IIF, K=100)
    # ------------------------------------------------------------------
    print("\n[5/8] Training & evaluating UserCF (Cosine + IIF, K=100)...")
    ucf = UserCFModel(n_items=n_items, top_k_neighbors=100, sim_power=1.5, use_iif=True).fit(train_ui_w)
    t0 = time.perf_counter()
    ucf_scores = ucf.score_batch(
        [u.history for u in eval_test],
        exclude_user_idxs=[u.raw_user_id for u in eval_test],
    )
    ucf_recs = {}
    for pos, u in enumerate(eval_test):
        chosen = catalog.collapse_and_filter_scores(ucf_scores[pos], u.history, top_k=20, exclude_wish=True)
        ucf_recs[u.user_idx] = [idx for idx, _ in chosen]
    ucf_ms = (time.perf_counter() - t0) * 1000.0 / len(eval_test)
    record_model(
        "UserCF_IIF_K100",
        evaluate_predictions(catalog, eval_test, ucf_recs, item_counts, total_nnz),
        {
            "train_time_sec": round(ucf.train_time_sec, 2),
            "storage_mb": round(ucf.storage_bytes() / (1024 * 1024), 2),
            "infer_ms_per_user": round(ucf_ms, 3),
            "supports_foldin": True,
        },
    )
    del ucf, ucf_scores

    # ------------------------------------------------------------------
    # 6. Implicit ALS (GPU Cholesky WALS on RTX 5070)
    # ------------------------------------------------------------------
    print("\n[6/8] Training & tuning Implicit ALS (RTX 5070 GPU Cholesky)...")
    als_configs = [
        ("d64_a15_r0.1", dict(factors=64, alpha=15.0, regularization=0.1, iterations=12)),
        ("d128_a15_r0.1", dict(factors=128, alpha=15.0, regularization=0.1, iterations=12)),
        ("d128_a30_r0.5", dict(factors=128, alpha=30.0, regularization=0.5, iterations=12)),
        ("d256_a20_r0.5", dict(factors=256, alpha=20.0, regularization=0.5, iterations=12)),
    ]
    als_val_log = {}
    best_als = None
    best_als_ndcg = -1.0
    best_als_name = ""

    for cname, cfg in als_configs:
        m = ImplicitALSModel(n_items=n_items, seed=SEED, device=device, **cfg).fit(train_ui_w)
        val_recs, _ = score_and_collapse(catalog, eval_val, lambda u, m=m: m.score_user(u.history, train_user_idx=u.raw_user_id))
        vres = evaluate_predictions(catalog, eval_val, val_recs, item_counts, total_nnz)["overall"]
        als_val_log[cname] = {"ndcg20": vres["ndcg20"], "recall20": vres["recall20"], "hit20": vres["hit20"], "cov20": vres["catalog_coverage20"], "train_sec": round(m.train_time_sec, 2)}
        print(f"    [VAL] ALS/{cname:16s}: NDCG@20={vres['ndcg20']:.4f} Rec@20={vres['recall20']:.4f} Cov={vres['catalog_coverage20']:.4f} ({m.train_time_sec:.1f}s)")
        if vres["ndcg20"] > best_als_ndcg:
            best_als_ndcg = vres["ndcg20"]
            best_als = m
            best_als_name = cname

    ablations["ALS"] = als_val_log
    # Evaluate BOTH native (in-train factors + fold-in for unseen) AND pure fold-in for ALL users (quantifying fold-in gap!)
    als_recs, als_ms = score_and_collapse(catalog, eval_test, lambda u: best_als.score_user(u.history, train_user_idx=u.raw_user_id, force_foldin=False))
    record_model(
        "ALS_Best",
        evaluate_predictions(catalog, eval_test, als_recs, item_counts, total_nnz),
        {
            "best_config": best_als_name,
            "factors": best_als.factors,
            "train_time_sec": round(best_als.train_time_sec, 2),
            "storage_mb_full": round(best_als.storage_bytes(item_only_fp16=False) / (1024 * 1024), 2),
            "storage_mb_item_fp16": round(best_als.storage_bytes(item_only_fp16=True) / (1024 * 1024), 2),
            "infer_ms_per_user": round(als_ms, 3),
            "supports_foldin": True,
        },
    )
    als_fold_recs, als_f_ms = score_and_collapse(catalog, eval_test, lambda u: best_als.score_user(u.history, train_user_idx=-1, force_foldin=True))
    record_model(
        "ALS_PureFoldIn_All",
        evaluate_predictions(catalog, eval_test, als_fold_recs, item_counts, total_nnz),
        {
            "best_config": best_als_name,
            "infer_ms_per_user": round(als_f_ms, 3),
            "supports_foldin": True,
        },
    )
    np.savez(
        MODELS_DIR / "als_best.npz",
        item_factors=best_als.item_factors,
        YtY_reg=best_als.YtY_reg,
        alpha=np.array([best_als.alpha], dtype=np.float32),
        regularization=np.array([best_als.regularization], dtype=np.float32),
    )
    # Save native user factors only for eval_test in-train users to keep disk tiny
    test_in_ids = np.array([u.raw_user_id for u in eval_test if u.raw_user_id >= 0], dtype=np.int32)
    np.savez(MODELS_DIR / "als_test_user_factors.npz", train_user_ids=test_in_ids, user_factors=best_als.user_factors[test_in_ids])
    del best_als

    # ------------------------------------------------------------------
    # 7. Manhai-Deep MSE (windrises/recommendation bgm-deep.py) & Mult-VAE
    # ------------------------------------------------------------------
    print("\n[7/8] Training Manhai-Deep (windrises bgm-deep.py MSE) and Mult-VAE on RTX 5070...")
    manhai = ManhaiDeepMSEModel(
        n_users=n_train_users, n_items=n_items, emb_dim=128, epochs=10, batch_size=16384, lr=1e-3, seed=SEED, device=device
    ).fit(exp_npz["u"], exp_npz["i"], exp_npz["r"])
    print(f"    Manhai-Deep MSE trained in {manhai.train_time_sec:.1f}s | Val RMSE={manhai.val_rmse:.4f}, MAE={manhai.val_mae:.4f}")

    # Evaluate Manhai-Deep MSE on in-train users (raw MLP rating prediction & >=50-rating filtered MLP & item-emb cosine fold-in!)
    in_train_test = [u for u in eval_test if not u.is_unseen]
    # Note: for unseen users, native MLP cannot score -> returns empty; item-emb cosine CAN fold-in!
    # To evaluate cleanly on full 5000 test set, measure native MLP (zeros on unseen) AND filtered MLP AND item-emb fold-in!
    manhai_raw_recs, manhai_ms = score_and_collapse(catalog, eval_test, lambda u: manhai.score_user(u.raw_user_id, min_item_ratings=0))
    record_model(
        "Manhai_Deep_MSE_Raw",
        evaluate_predictions(catalog, eval_test, manhai_raw_recs, item_counts, total_nnz),
        {
            "val_rmse": round(manhai.val_rmse, 4),
            "val_mae": round(manhai.val_mae, 4),
            "train_time_sec": round(manhai.train_time_sec, 2),
            "storage_mb": round(manhai.storage_bytes() / (1024 * 1024), 2),
            "infer_ms_per_user": round(manhai_ms, 3),
            "supports_foldin": False,
        },
    )
    manhai_filt_recs, _ = score_and_collapse(catalog, eval_test, lambda u: manhai.score_user(u.raw_user_id, min_item_ratings=50))
    record_model(
        "Manhai_Deep_MSE_Min50",
        evaluate_predictions(catalog, eval_test, manhai_filt_recs, item_counts, total_nnz),
        {
            "val_rmse": round(manhai.val_rmse, 4),
            "val_mae": round(manhai.val_mae, 4),
            "train_time_sec": round(manhai.train_time_sec, 2),
            "storage_mb": round(manhai.storage_bytes() / (1024 * 1024), 2),
            "supports_foldin": False,
        },
    )
    manhai_emb_recs, manhai_emb_ms = score_and_collapse(catalog, eval_test, lambda u: manhai.score_user_by_item_emb(u.history))
    record_model(
        "Manhai_Deep_ItemEmbFoldIn",
        evaluate_predictions(catalog, eval_test, manhai_emb_recs, item_counts, total_nnz),
        {
            "train_time_sec": round(manhai.train_time_sec, 2),
            "storage_mb_item_fp16": round(manhai.item_emb_np.size * 2 / (1024 * 1024), 2),
            "infer_ms_per_user": round(manhai_emb_ms, 3),
            "supports_foldin": True,
        },
    )
    np.save(MODELS_DIR / "manhai_item_emb.npy", manhai.item_emb_np)
    del manhai

    # Modern neural collaborative baseline: Mult-VAE (fixes MSE bias & supports 100% zero-shot fold-in!)
    mvae = MultVAEModel(
        n_items=n_items, hidden_dim=512, latent_dim=128, dropout=0.5, epochs=25, batch_size=512, lr=1e-3, min_item_interactions=5, seed=SEED, device=device
    ).fit(train_ui_w)
    t0 = time.perf_counter()
    mvae_scores = mvae.score_batch([u.history for u in eval_test])
    mvae_recs = {}
    for pos, u in enumerate(eval_test):
        chosen = catalog.collapse_and_filter_scores(mvae_scores[pos], u.history, top_k=20, exclude_wish=True)
        mvae_recs[u.user_idx] = [idx for idx, _ in chosen]
    mvae_ms = (time.perf_counter() - t0) * 1000.0 / len(eval_test)
    record_model(
        "Neural_MultVAE",
        evaluate_predictions(catalog, eval_test, mvae_recs, item_counts, total_nnz),
        {
            "train_time_sec": round(mvae.train_time_sec, 2),
            "storage_mb_fp32": round(mvae.storage_bytes(fp16=False) / (1024 * 1024), 2),
            "storage_mb_fp16": round(mvae.storage_bytes(fp16=True) / (1024 * 1024), 2),
            "infer_ms_per_user": round(mvae_ms, 3),
            "supports_foldin": True,
        },
    )
    torch.save({"state_dict": mvae.net.state_dict(), "active_items": mvae.active_items, "hidden_dim": mvae.hidden_dim, "latent_dim": mvae.latent_dim}, MODELS_DIR / "multvae.pt")
    del mvae, mvae_scores

    # ------------------------------------------------------------------
    # 8. LightGCN (Classic BPR vs Improved InfoNCE/SSM on RTX 5070)
    # ------------------------------------------------------------------
    print("\n[8/8] Training & tuning LightGCN (BPR vs SSM/InfoNCE on RTX 5070)...")
    lgcn_val_log = {}

    # 8a. Classic LightGCN-BPR (K=3, d=128)
    lgcn_bpr = LightGCNModel(
        n_users=n_train_users, n_items=n_items, emb_dim=128, n_layers=3, loss_type="bpr",
        reg_weight=1e-4, lr=5e-3, epochs=35, batch_size=16384, seed=SEED, device=device,
    ).fit(train_ui_w)
    bpr_recs, bpr_ms = score_and_collapse(catalog, eval_test, lambda u: lgcn_bpr.score_user(u.history, train_user_idx=u.raw_user_id, deg_power=0.25))
    record_model(
        "LightGCN_BPR_L3_D128",
        evaluate_predictions(catalog, eval_test, bpr_recs, item_counts, total_nnz),
        {
            "train_time_sec": round(lgcn_bpr.train_time_sec, 2),
            "storage_mb_full": round(lgcn_bpr.storage_bytes(item_only_fp16=False) / (1024 * 1024), 2),
            "storage_mb_item_fp16": round(lgcn_bpr.storage_bytes(item_only_fp16=True) / (1024 * 1024), 2),
            "infer_ms_per_user": round(bpr_ms, 3),
            "supports_foldin": True,
        },
    )
    del lgcn_bpr

    # 8b. LightGCN-SSM (Cosine InfoNCE, tune layers & tau on Val)
    best_lgcn = None
    best_lgcn_ndcg = -1.0
    best_lgcn_name = ""
    for cname, cfg in [
        ("L2_D128_tau0.15", dict(emb_dim=128, n_layers=2, tau=0.15, n_neg=512, epochs=40)),
        ("L3_D128_tau0.15", dict(emb_dim=128, n_layers=3, tau=0.15, n_neg=512, epochs=40)),
        ("L3_D128_tau0.22", dict(emb_dim=128, n_layers=3, tau=0.22, n_neg=512, epochs=40)),
    ]:
        m = LightGCNModel(
            n_users=n_train_users, n_items=n_items, loss_type="ssm",
            reg_weight=1e-5, lr=5e-3, batch_size=8192, seed=SEED, device=device, **cfg,
        ).fit(train_ui_w)
        val_recs, _ = score_and_collapse(catalog, eval_val, lambda u, m=m: m.score_user(u.history, train_user_idx=u.raw_user_id, deg_power=0.25))
        vres = evaluate_predictions(catalog, eval_val, val_recs, item_counts, total_nnz)["overall"]
        lgcn_val_log[cname] = {"ndcg20": vres["ndcg20"], "recall20": vres["recall20"], "hit20": vres["hit20"], "cov20": vres["catalog_coverage20"], "train_sec": round(m.train_time_sec, 2)}
        print(f"    [VAL] LightGCN-SSM/{cname:16s}: NDCG@20={vres['ndcg20']:.4f} Rec@20={vres['recall20']:.4f} Cov={vres['catalog_coverage20']:.4f} ({m.train_time_sec:.1f}s)")
        if vres["ndcg20"] > best_lgcn_ndcg:
            best_lgcn_ndcg = vres["ndcg20"]
            best_lgcn = m
            best_lgcn_name = cname

    ablations["LightGCN_SSM"] = lgcn_val_log
    # Tune inductive fold-in degree power on Val unseen users
    val_unseen = [u for u in eval_val if u.is_unseen]
    best_dp = 0.25
    best_dp_ndcg = -1.0
    for dp in (0.0, 0.25, 0.5, 0.75):
        vrecs, _ = score_and_collapse(catalog, val_unseen, lambda u, dp=dp: best_lgcn.score_user(u.history, train_user_idx=-1, force_foldin=True, deg_power=dp))
        vn = evaluate_predictions(catalog, val_unseen, vrecs, item_counts, total_nnz)["overall"]["ndcg20"]
        if vn > best_dp_ndcg:
            best_dp_ndcg = vn
            best_dp = dp
    print(f"    [VAL] Best LightGCN inductive fold-in deg_power={best_dp} (Unseen NDCG@20={best_dp_ndcg:.4f})")

    lgcn_recs, lgcn_ms = score_and_collapse(catalog, eval_test, lambda u: best_lgcn.score_user(u.history, train_user_idx=u.raw_user_id, deg_power=best_dp))
    record_model(
        "LightGCN_SSM_Best",
        evaluate_predictions(catalog, eval_test, lgcn_recs, item_counts, total_nnz),
        {
            "best_config": best_lgcn_name,
            "foldin_deg_power": best_dp,
            "train_time_sec": round(best_lgcn.train_time_sec, 2),
            "storage_mb_full": round(best_lgcn.storage_bytes(item_only_fp16=False) / (1024 * 1024), 2),
            "storage_mb_item_fp16": round(best_lgcn.storage_bytes(item_only_fp16=True) / (1024 * 1024), 2),
            "infer_ms_per_user": round(lgcn_ms, 3),
            "supports_foldin": True,
        },
    )
    lgcn_fold_recs, lgcn_f_ms = score_and_collapse(catalog, eval_test, lambda u: best_lgcn.score_user(u.history, train_user_idx=-1, force_foldin=True, deg_power=best_dp))
    record_model(
        "LightGCN_SSM_PureFoldIn_All",
        evaluate_predictions(catalog, eval_test, lgcn_fold_recs, item_counts, total_nnz),
        {
            "best_config": best_lgcn_name,
            "foldin_deg_power": best_dp,
            "infer_ms_per_user": round(lgcn_f_ms, 3),
            "supports_foldin": True,
        },
    )
    np.savez(
        MODELS_DIR / "lightgcn_best.npz",
        item_emb=best_lgcn.final_item_emb,
        item_deg=best_lgcn.item_deg,
        deg_power=np.array([best_dp], dtype=np.float32),
    )
    np.savez(MODELS_DIR / "lightgcn_test_user_emb.npz", train_user_ids=test_in_ids, user_emb=best_lgcn.final_user_emb[test_in_ids])

    out_payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "models": results,
        "validation_ablations": ablations,
    }
    out_path = RESULTS_DIR / "model_benchmark.json"
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nAll models evaluated! Saved to {out_path}")


if __name__ == "__main__":
    main()
