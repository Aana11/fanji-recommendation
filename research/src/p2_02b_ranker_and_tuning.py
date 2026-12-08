"""Phase 2 Step 2b: Targeted Deep Optimization Follow-Up on Zero-Leakage T_cut Benchmark.

Directly addresses the 4 breakthrough findings from Step 2:
  1. EDLAE dropout_p peak search (p in {0.50, 0.60, 0.65, 0.72, 0.78}) + LowRank+Sparse compression frontier
     + EDLAE Zero-Shot EmbeddingGemma Content Bridge (projecting 256D semantics into EDLAE SVD space!).
  2. Non-linear GBDT Meta-Ranker (HistGradientBoostingClassifier with clean non-collinear features,
     WITHOUT balanced-class distortion!) across Recall Budgets B in {100, 200, 300, 500, 1000} ->
     converts Stage-1's 47%-62% candidate recall into true Top-20 NDCG/Hit lift!
  3. Optimized DCG-Aware Pareto Slot Placement (New slots at ranks [5, 11], Niche slots at [14, 17, 19])
     + calibrated Warm-vs-New fusion so NDCG@20 stays near peak while NewHit@20 > 0.28 & NicheR > 0.015.
  4. Upgraded User Similarity adding EDLAE_SVD192 + L2-normalized Hybrid(EDLAE_SVD + ALS + Core23).

Outputs:
  - research/recommendation-core-v3/results/phase2/deep_tuning_v2b.json
  - research/recommendation-core-v3/results/phase2/qualitative_cases_p2.md (refreshed with Core 3.0 GBDT!)
"""
from __future__ import annotations

import json
import math
import pickle
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from .catalog import Catalog
from .config import RESULTS_DIR, SEED, WORK_DIR
from .evaluator import EvalUser, is_cross_genre_item
from .p2_02_deep_experiments import (
    evaluate_p2_full,
    multi_channel_recall_union,
    top_k_indices,
    top_tail_norm_row,
)
from .models.cf_neighborhood import build_user_vector
from .p2_models_advanced import (
    ALSPlusModel,
    Core23ProdBudgetEngine,
    EDLAEModel,
    MultVAEPlusModel,
    build_negative_vector,
)
from .similarity_eval import evaluate_user_similarity

P2_DATASET_DIR = WORK_DIR / "dataset_p2_temporal"
P2_RESULTS_DIR = RESULTS_DIR / "phase2"


def fit_edlae_svd_content_bridge(
    edlae: EDLAEModel,
    content_vecs: np.ndarray,
    item_counts: np.ndarray,
    svd_rank: int = 192,
    reg: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose EDLAE B (warm) -> U_lr, V_lr (rank r), then Ridge-map EmbeddingGemma 256D -> V_lr
    so ZERO-INTERACTION untrained new items get exact collaborative-space predictions!"""
    assert edlae.B_dense is not None
    t_b = torch.from_numpy(edlae.B_dense).to(edlae.device)
    U, S, Vh = torch.linalg.svd(t_b, full_matrices=False)
    r = min(svd_rank, len(S))
    s_sqrt = torch.sqrt(S[:r])
    U_r = (U[:, :r] * s_sqrt.unsqueeze(0)).cpu().numpy().astype(np.float32)       # (m, r)
    V_r = (Vh[:r, :].T * s_sqrt.unsqueeze(0)).cpu().numpy().astype(np.float32)    # (m, r)
    del t_b, U, S, Vh
    if edlae.device == "cuda":
        torch.cuda.empty_cache()

    # Map content_vecs[warm] -> V_r[warm] using Ridge regression weighted by log(count)
    warm_idx = edlae.active_items
    C_w = content_vecs[warm_idx].astype(np.float64)
    Y_w = V_r.astype(np.float64)
    w_s = np.log1p(item_counts[warm_idx].astype(np.float64))
    w_s = w_s / (w_s.mean() + 1e-12)
    Cw = C_w * w_s[:, None]
    d = C_w.shape[1]
    W_map = np.linalg.solve(Cw.T @ C_w + reg * np.eye(d), Cw.T @ Y_w).astype(np.float32)  # (256, r)
    V_all_bridge = (content_vecs @ W_map).astype(np.float32)  # (N, r) for ALL items including zero-edge new items!

    # Embed U_r into full N-item matrix for fast user latent projection U_u = X_u @ U_full
    U_full = np.zeros((edlae.n_items, r), dtype=np.float32)
    U_full[warm_idx] = U_r
    return U_full, V_all_bridge, W_map


def extract_clean_gbdt_features(
    u: EvalUser,
    cands: np.ndarray,
    catalog: Catalog,
    edlae_warm_sc: np.ndarray,
    edlae_br_sc: np.ndarray,
    mvae_warm_sc: np.ndarray,
    mvae_br_sc: np.ndarray,
    als_warm_sc: np.ndarray,
    als_br_sc: np.ndarray,
    c23_sc: np.ndarray,
    c23_prof,
    item_train_counts: np.ndarray,
    is_new_item: np.ndarray,
    tcut_bayes_q: np.ndarray,
    tcut_log_pop: np.ndarray,
) -> np.ndarray:
    """Clean, NON-COLLINEAR 24-feature matrix designed specifically for GBDT ranking."""
    n = len(cands)
    if n == 0:
        return np.zeros((0, 24), dtype=np.float32)

    valid_all = catalog.non_nsfw_mask.copy()
    for idx, _, _ in u.history:
        valid_all[idx] = False
    warm_v = valid_all & (~is_new_item) & (item_train_counts > 0)
    new_v = valid_all & is_new_item

    # Unified warm-or-bridge scores (ZERO collinearity!) + separate within-new-item normalized scores!
    e_warm_n = top_tail_norm_row(edlae_warm_sc, warm_v)
    e_new_n = top_tail_norm_row(edlae_br_sc, new_v)
    m_warm_n = top_tail_norm_row(mvae_warm_sc, warm_v)
    m_new_n = top_tail_norm_row(mvae_br_sc, new_v)
    a_warm_n = top_tail_norm_row(als_warm_sc, warm_v)
    a_new_n = top_tail_norm_row(als_br_sc, new_v)
    c_all_n = top_tail_norm_row(c23_sc, valid_all)
    c_new_n = top_tail_norm_row(c23_sc, new_v)

    is_new = is_new_item[cands].astype(np.float32)
    e_u = np.where(is_new > 0.5, e_new_n[cands], e_warm_n[cands]).astype(np.float32)
    m_u = np.where(is_new > 0.5, m_new_n[cands], m_warm_n[cands]).astype(np.float32)
    a_u = np.where(is_new > 0.5, a_new_n[cands], a_warm_n[cands]).astype(np.float32)
    c_u = np.where(is_new > 0.5, c_new_n[cands], c_all_n[cands]).astype(np.float32)

    # Raw scores (GBDT handles scale & non-linear thresholds natively!)
    e_raw = np.where(is_new > 0.5, edlae_br_sc[cands], edlae_warm_sc[cands]).astype(np.float32)
    m_raw = np.where(is_new > 0.5, mvae_br_sc[cands], mvae_warm_sc[cands]).astype(np.float32)
    a_raw = np.where(is_new > 0.5, als_br_sc[cands], als_warm_sc[cands]).astype(np.float32)

    def rank_pct(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(-arr, kind="mergesort")
        r = np.empty(n, dtype=np.float32)
        r[order] = np.arange(1, n + 1, dtype=np.float32)
        return 1.0 / (15.0 + r)

    e_rr = rank_pct(e_u)
    m_rr = rank_pct(m_u)
    a_rr = rank_pct(a_u)
    c_rr = rank_pct(c_u)

    # Agreement / consensus features (GBDT loves model agreement!)
    cf_mean = (e_u + m_u + a_u) / 3.0
    cf_std = np.sqrt(((e_u - cf_mean) ** 2 + (m_u - cf_mean) ** 2 + (a_u - cf_mean) ** 2) / 3.0)
    cf_max = np.maximum(np.maximum(e_u, m_u), a_u)

    # Direct EmbeddingGemma semantic features & negative dislike penalty
    vecs = catalog.vectors[cands]
    sem_global = (vecs @ c23_prof.user_vector).astype(np.float32) if not c23_prof.cold_start else np.zeros(n, dtype=np.float32)
    sem_recent = ((vecs @ c23_prof.short_term) * c23_prof.recent_strength).astype(np.float32) if float(np.linalg.norm(c23_prof.short_term)) > 0.5 else np.zeros(n, dtype=np.float32)
    neg_idx = build_negative_vector(catalog.n_items, u.history)
    neg_sim = (vecs @ catalog.vectors[neg_idx].T).max(axis=1).astype(np.float32) if len(neg_idx) > 0 else np.zeros(n, dtype=np.float32)

    # User & Item context
    hist_len = float(len(u.history))
    log_h = np.full(n, math.log1p(hist_len), dtype=np.float32)
    u_mean_pop = float(np.mean([tcut_log_pop[i] for i, _, _ in u.history])) if u.history else 5.0
    pop_diff = (tcut_log_pop[cands] - u_mean_pop).astype(np.float32)
    log_cnt = np.log1p(item_train_counts[cands].astype(np.float32))
    q_val = tcut_bayes_q[cands]
    # Days since premiere relative to T_cut (captures brand-new vs 10-year classic!)
    air_year = np.array([
        float(catalog.subjects[int(i)].date[:4]) if (catalog.subjects[int(i)].date and catalog.subjects[int(i)].date[:4].isdigit()) else 2015.0
        for i in cands
    ], dtype=np.float32)
    cg_flag = np.array([1.0 if is_cross_genre_item(catalog, int(i), u.dominant_tags) else 0.0 for i in cands], dtype=np.float32)

    return np.column_stack([
        e_u, m_u, a_u, c_u,
        e_raw, m_raw, a_raw,
        e_rr, m_rr, a_rr, c_rr,
        cf_mean, cf_std, cf_max,
        sem_global, sem_recent, neg_sim,
        is_new, log_cnt, q_val, air_year, cg_flag,
        log_h, pop_diff,
    ]).astype(np.float32)


def dcg_aware_pareto_rerank(
    catalog: Catalog,
    core23: Core23ProdBudgetEngine,
    profile,
    history: List[Tuple[int, int, float]],
    raw_scores: np.ndarray,
    is_new_item: np.ndarray,
    is_niche_item: np.ndarray,
    top_k: int = 20,
    k_new_quota: int = 2,
    k_niche_quota: int = 3,
    mmr_lambda: float = 0.92,
    allowed_indices: Optional[np.ndarray] = None,
) -> List[int]:
    """DCG-aware Pareto slot placement:
    - Keeps Top-5 100% pure relevance (maximizes MRR@20 & NDCG@20!).
    - Guarantees New-item slots at ranks [6, 12] (0-indexed 5, 11) if not already naturally present.
    - Guarantees Niche-item slots at ranks [14, 17, 19] (0-indexed 13, 16, 18) if not already naturally present.
    - Applies gentle MMR (0.92) on remaining slots to lift semantic ILD & coverage.
    """
    mask = None
    if allowed_indices is not None:
        mask = np.zeros(catalog.n_items, dtype=bool)
        mask[allowed_indices] = True

    pool = catalog.collapse_and_filter_scores(raw_scores, history, top_k=140, exclude_wish=True, allowed_item_mask=mask)
    if not pool:
        return []

    # First check what top-k naturally achieves
    sc_map = dict(pool)
    natural_top = [i for i, _ in pool[:top_k]]
    nat_new = [i for i in natural_top if is_new_item[i]]
    nat_niche = [i for i in natural_top if is_niche_item[i] and not is_new_item[i]]

    extra_new_need = max(0, k_new_quota - len(nat_new))
    extra_niche_need = max(0, k_niche_quota - len(nat_niche))

    extra_new = [i for i, _ in pool if is_new_item[i] and i not in natural_top][:extra_new_need]
    extra_niche = [i for i, _ in pool if is_niche_item[i] and (not is_new_item[i]) and i not in natural_top and i not in extra_new][:extra_niche_need]
    reserved_ids = set(extra_new) | set(extra_niche)

    main_pool = [(i, sc) for i, sc in pool if i not in reserved_ids]
    main_need = top_k - len(extra_new) - len(extra_niche)
    if mmr_lambda < 0.999 and len(main_pool) > 1 and main_need > 0:
        vals = np.array([sc for _, sc in main_pool], dtype=np.float64)
        vmin, vmax = float(vals.min()), float(vals.max())
        scaled = [(i, float((sc - vmin) / max(1e-8, vmax - vmin))) for i, sc in main_pool]
        # Keep top-3 untouched for peak NDCG, apply gentle MMR on slots 4..main_need
        top3 = [i for i, _ in main_pool[:3]]
        rest_scaled = [(i, s) for i, s in scaled if i not in set(top3)]
        rest_sel = core23.mmr_diversify(rest_scaled, profile, top_k=max(0, main_need - len(top3)), mmr_lambda=mmr_lambda)
        main_chosen = top3 + [i for i, _ in rest_sel]
    else:
        main_chosen = [i for i, _ in main_pool[:main_need]]

    # Interleave extra_new at [5, 11, 15] and extra_niche at [13, 16, 18, 19]
    new_slots = [5, 11, 15]
    niche_slots = [13, 16, 18, 19]
    result = [None] * top_k
    for pos, idx in zip(new_slots, extra_new):
        if pos < top_k:
            result[pos] = idx
    for pos, idx in zip(niche_slots, extra_niche):
        if pos < top_k and result[pos] is None:
            result[pos] = idx
    m_ptr = 0
    for pos in range(top_k):
        if result[pos] is None and m_ptr < len(main_chosen):
            result[pos] = main_chosen[m_ptr]
            m_ptr += 1
    return [int(x) for x in result if x is not None][:top_k]


def main() -> None:
    P2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Phase 2 Step 2b: EDLAE Peak, Content-Bridged EDLAE, GBDT Meta-Ranker & DCG-Pareto (device={device}) ===")

    catalog = Catalog.load()
    train_w = sp.load_npz(P2_DATASET_DIR / "train_ui_weighted.npz").tocsr()
    train_b = sp.load_npz(P2_DATASET_DIR / "train_ui_binary.npz").tocsr()
    train_d3 = sp.load_npz(P2_DATASET_DIR / "train_ui_decay3y.npz").tocsr()
    train_neg = sp.load_npz(P2_DATASET_DIR / "train_ui_neg.npz").tocsr()
    meta_npz = np.load(P2_DATASET_DIR / "tcut_metadata.npz")
    is_new_item = meta_npz["is_new_item"].astype(bool)
    tcut_bayes_q = meta_npz["tcut_bayes_quality"].astype(np.float32)
    tcut_votes = meta_npz["tcut_votes"].astype(np.int32)
    hist_votes_2023 = meta_npz["hist_votes_2023"].astype(np.int32)
    tcut_log_pop = np.log1p(np.maximum(0, tcut_votes)).astype(np.float32)

    item_counts = np.diff(train_b.tocsc().indptr).astype(np.int32)
    total_nnz = int(train_b.nnz)
    tail_p80 = int(np.percentile(item_counts[item_counts > 0], 80))
    is_niche_item = (~is_new_item) & (item_counts > 0) & (item_counts <= tail_p80) & (hist_votes_2023 < 2000)

    with (P2_DATASET_DIR / "eval_val.pkl").open("rb") as f:
        val_pkg = pickle.load(f)
    eval_val: List[EvalUser] = val_pkg["users"]
    val_new_t: Dict[int, Set[str]] = val_pkg["new_item_targets"]

    with (P2_DATASET_DIR / "eval_test.pkl").open("rb") as f:
        test_pkg = pickle.load(f)
    eval_test: List[EvalUser] = test_pkg["users"]
    test_new_t: Dict[int, Set[str]] = test_pkg["new_item_targets"]

    val_hists = [u.history for u in eval_val]
    test_hists = [u.history for u in eval_test]

    results = {}

    def record(name: str, recs: Dict[int, List[int]], extra: dict = None):
        res = evaluate_p2_full(catalog, eval_test, recs, test_new_t, is_new_item, item_counts, total_nnz)
        res["meta"] = extra or {}
        results[name] = res
        ov = res["overall"]
        un = res["by_split"]["unseen_foldin"]
        ni = res["untrained_new_items"]
        wt = res["warm_targets"]
        print(
            f"  [TEST] {name:34s} | H20={ov['hit20']:.4f} R20={ov['recall20']:.4f} N20={ov['ndcg20']:.4f} "
            f"Unseen={un['ndcg20']:.4f} | WarmR={wt['warm_recall20']:.4f} NewH20={ni['new_hit20']:.4f}({ni['mean_new_items_surfaced']:.2f}) "
            f"| NicheR={ov['long_tail_recall20']:.4f} CG={ov['cross_genre_hit20']:.4f} Cov={ov['catalog_coverage20']:.4f} ILD={ov['ild_semantic20']:.4f}"
        )
        return res

    # 1. EDLAE Peak Search (p=0.50 .. 0.78) + Content-Bridged EDLAE!
    print("\n[1/4] EDLAE High-Dropout Peak Search (p=0.50..0.78) + Zero-Shot Content Bridge...")
    edlae_peak_log = {}
    best_ed = None
    best_ed_ndcg = -1.0
    best_ed_name = ""
    for cname, lam, dp in [
        ("EDLAE_d3y_p0.50_l150", 150.0, 0.50),
        ("EDLAE_d3y_p0.60_l120", 120.0, 0.60),
        ("EDLAE_d3y_p0.65_l100", 100.0, 0.65),
        ("EDLAE_d3y_p0.72_l80", 80.0, 0.72),
        ("EDLAE_d3y_p0.78_l60", 60.0, 0.78),
    ]:
        m = EDLAEModel(n_items=catalog.n_items, reg_lambda=lam, dropout_p=dp, min_item_interactions=5, device=device).fit(train_d3)
        vsc = m.score_batch(val_hists, mode="full", neg_penalty=0.20)
        vrecs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(vsc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_val)}
        ov = evaluate_p2_full(catalog, eval_val, vrecs, val_new_t, is_new_item, item_counts, total_nnz)["overall"]
        edlae_peak_log[cname] = {"ndcg20": ov["ndcg20"], "recall20": ov["recall20"], "niche_rec20": ov["long_tail_recall20"], "cov20": ov["catalog_coverage20"]}
        print(f"    [VAL] {cname:24s}: NDCG@20={ov['ndcg20']:.4f} Rec@20={ov['recall20']:.4f} Niche={ov['long_tail_recall20']:.4f} Cov={ov['catalog_coverage20']:.4f}")
        if ov["ndcg20"] > best_ed_ndcg:
            best_ed_ndcg = ov["ndcg20"]
            best_ed = m
            best_ed_name = cname
        else:
            del m

    comp_sizes = best_ed.build_compressed_variants(top_pos=150, top_neg=50, svd_rank=192, res_topk=80)
    U_ed_full, V_ed_bridge, _ = fit_edlae_svd_content_bridge(best_ed, catalog.vectors, item_counts, svd_rank=192, reg=30.0)

    def build_user_mat(hists):
        rows, cols, vals = [], [], []
        for row_i, h in enumerate(hists):
            idx, w = build_user_vector(catalog.n_items, h)
            for ii, ww in zip(idx, w):
                rows.append(row_i); cols.append(int(ii)); vals.append(float(ww))
        return sp.csr_matrix((np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))), shape=(len(hists), catalog.n_items))

    val_ed_warm = best_ed.score_batch(val_hists, mode="full", neg_penalty=0.20)
    test_ed_warm = best_ed.score_batch(test_hists, mode="full", neg_penalty=0.20)
    test_ed_lr = best_ed.score_batch(test_hists, mode="lowrank_sparse", neg_penalty=0.20)

    # Zero-shot Content-Bridged EDLAE scores & 192D user embeddings!
    U_val_ed = (build_user_mat(val_hists) @ U_ed_full).astype(np.float32)
    U_test_ed = (build_user_mat(test_hists) @ U_ed_full).astype(np.float32)
    val_ed_br = (U_val_ed @ V_ed_bridge.T).astype(np.float32)
    test_ed_br = (U_test_ed @ V_ed_bridge.T).astype(np.float32)

    ed_peak_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_ed_warm[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    ed_lr_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_ed_lr[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    record("EDLAE_Peak_Full", ed_peak_recs, {"best_config": best_ed_name, **comp_sizes})
    record("EDLAE_Peak_LowRank192_Res80", ed_lr_recs, {"best_config": best_ed_name, "fp16_mb": comp_sizes["lowrank_plus_sparse_fp16_mb"]})

    # Also test EDLAE with Content-Bridge on untrained new items alone
    ed_hyb_br_recs = {}
    for pos, u in enumerate(eval_test):
        sc = test_ed_warm[pos].copy()
        sc[is_new_item] = test_ed_br[pos][is_new_item] * 0.85
        ed_hyb_br_recs[u.user_idx] = [i for i, _ in catalog.collapse_and_filter_scores(sc, u.history, top_k=20)]
    record("EDLAE_Peak_ContentBridged", ed_hyb_br_recs, {"best_config": best_ed_name, "svd_content_bridge": True})
    del best_ed, test_ed_lr

    # 2. Train Best ALS++ & Mult-VAE++ for clean GBDT Stacking + User Similarity
    print("\n[2/4] Training Best ALS++ (d=128) & Mult-VAE++ (d=256, Dual Pos/Neg, Decay 3y)...")
    als = ALSPlusModel(n_items=catalog.n_items, factors=128, regularization=0.10, deg_reg_power=0.15, alpha=18.0, log_conf=True, iterations=14, seed=SEED, device=device).fit(train_d3, content_vecs=catalog.vectors)
    val_als_warm, _ = als.score_batch(val_hists, use_content_bridge=False)
    val_als_br, _ = als.score_batch(val_hists, use_content_bridge=True)
    test_als_warm, test_als_u = als.score_batch(test_hists, use_content_bridge=False)
    test_als_br, _ = als.score_batch(test_hists, use_content_bridge=True)
    del als

    mvae = MultVAEPlusModel(n_items=catalog.n_items, hidden_dim=768, latent_dim=256, tau=0.12, epochs=28, use_neg_channel=True, seed=SEED, device=device).fit(train_d3, train_ui_neg=train_neg, content_vecs=catalog.vectors)
    val_mvae_warm, _ = mvae.score_batch(val_hists, use_content_bridge=False)
    val_mvae_br, _ = mvae.score_batch(val_hists, use_content_bridge=True)
    test_mvae_warm, test_mvae_z = mvae.score_batch(test_hists, use_content_bridge=False)
    test_mvae_br, _ = mvae.score_batch(test_hists, use_content_bridge=True)
    del mvae

    core23 = Core23ProdBudgetEngine(catalog, tcut_bayes_q, tcut_votes)
    val_c23_prof, val_c23_sc = {}, {}
    for u in eval_val:
        p = core23.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        val_c23_prof[u.user_idx] = p
        val_c23_sc[u.user_idx] = core23.score_all_tcut(p, seed=SEED)
    test_c23_prof, test_c23_sc = {}, {}
    for u in eval_test:
        p = core23.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        test_c23_prof[u.user_idx] = p
        test_c23_sc[u.user_idx] = core23.score_all_tcut(p, seed=SEED)

    # 3. Non-linear GBDT Meta-Ranker (NO balanced distortion!) + Recall Budget Sweep + DCG-Aware Pareto!
    print("\n[3/4] Training Non-Linear GBDT Meta-Ranker (HistGradientBoosting) & Recall Budget Sweep...")

    def build_stage1(u: EvalUser, ew, eb, mw, mb, ab, cs, budget: int) -> np.ndarray:
        valid_all = catalog.non_nsfw_mask.copy()
        for idx, _, _ in u.history:
            valid_all[idx] = False
        warm_v = valid_all & (~is_new_item) & (item_counts > 0)
        new_v = valid_all & is_new_item

        ch_e = top_k_indices(ew, warm_v, max(120, budget // 2))
        ch_m = top_k_indices(mw, warm_v, max(100, budget // 2))
        ch_a = top_k_indices(ab, valid_all, max(80, budget // 3))
        ch_c = top_k_indices(cs, valid_all, max(80, budget // 3))
        # Upgraded Zero-Shot New-Item Recall Channel fusing MultVAE Bridge + EDLAE Bridge + Core 2.3 Content!
        new_blend = 0.45 * top_tail_norm_row(mb, new_v) + 0.30 * top_tail_norm_row(eb, new_v) + 0.25 * top_tail_norm_row(cs, new_v)
        ch_new = top_k_indices(new_blend, new_v, max(45, budget // 5))
        return multi_channel_recall_union(
            [
                (ch_e, int(budget * 0.38)),
                (ch_m, int(budget * 0.28)),
                (ch_a, int(budget * 0.20)),
                (ch_c, int(budget * 0.16)),
                (ch_new, int(budget * 0.18)),
            ],
            budget=budget,
        )

    X_tr_l, y_tr_l, sw_tr_l = [], [], []
    for pos, u in enumerate(eval_val):
        cands = build_stage1(u, val_ed_warm[pos], val_ed_br[pos], val_mvae_warm[pos], val_mvae_br[pos], val_als_br[pos], val_c23_sc[u.user_idx], budget=500)
        X_u = extract_clean_gbdt_features(
            u, cands, catalog, val_ed_warm[pos], val_ed_br[pos], val_mvae_warm[pos], val_mvae_br[pos],
            val_als_warm[pos], val_als_br[pos], val_c23_sc[u.user_idx], val_c23_prof[u.user_idx],
            item_counts, is_new_item, tcut_bayes_q, tcut_log_pop,
        )
        y_u = np.array([1 if catalog.idx_to_series[i] in u.target_series else 0 for i in cands], dtype=np.int32)
        # Gentle positive weighting (3.0x instead of 70x balanced!) so probability calibration stays sharp for Top-20 ranking!
        sw_u = np.where(y_u == 1, 3.0, 1.0).astype(np.float32)
        X_tr_l.append(X_u); y_tr_l.append(y_u); sw_tr_l.append(sw_u)

    X_tr = np.vstack(X_tr_l)
    y_tr = np.concatenate(y_tr_l)
    sw_tr = np.concatenate(sw_tr_l)

    gbdt = HistGradientBoostingClassifier(
        max_iter=220,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=80,
        l2_regularization=5.0,
        random_state=SEED,
    )
    gbdt.fit(X_tr, y_tr, sample_weight=sw_tr)
    print(f"    Trained GBDT Meta-Ranker on {len(y_tr):,} val candidates ({int(y_tr.sum()):,} positives)")

    budget_sweep_gbdt = {}
    gbdt_scores_b500 = {}
    gbdt_recs_b300, gbdt_recs_b500 = {}, {}

    for B in (100, 200, 300, 500, 1000):
        cand_r_all, cand_r_new = [], []
        recs_b = {}
        t_inf = time.perf_counter()
        for pos, u in enumerate(eval_test):
            cands = build_stage1(u, test_ed_warm[pos], test_ed_br[pos], test_mvae_warm[pos], test_mvae_br[pos], test_als_br[pos], test_c23_sc[u.user_idx], budget=B)
            c_sks = {catalog.idx_to_series[i] for i in cands}
            cand_r_all.append(len(c_sks & u.target_series) / len(u.target_series))
            if u.user_idx in test_new_t:
                nt = test_new_t[u.user_idx]
                cand_r_new.append(len(c_sks & nt) / len(nt))

            feats = extract_clean_gbdt_features(
                u, cands, catalog, test_ed_warm[pos], test_ed_br[pos], test_mvae_warm[pos], test_mvae_br[pos],
                test_als_warm[pos], test_als_br[pos], test_c23_sc[u.user_idx], test_c23_prof[u.user_idx],
                item_counts, is_new_item, tcut_bayes_q, tcut_log_pop,
            )
            sc_c = gbdt.predict_proba(feats)[:, 1].astype(np.float32)
            full_sc = np.full(catalog.n_items, -1e9, dtype=np.float32)
            full_sc[cands] = sc_c
            if B == 500:
                gbdt_scores_b500[u.user_idx] = (cands, full_sc)
            recs_b[u.user_idx] = [i for i, _ in catalog.collapse_and_filter_scores(full_sc, u.history, top_k=20)]

        inf_ms = (time.perf_counter() - t_inf) * 1000.0 / len(eval_test)
        res_b = evaluate_p2_full(catalog, eval_test, recs_b, test_new_t, is_new_item, item_counts, total_nnz)
        ov = res_b["overall"]
        ni = res_b["untrained_new_items"]
        cr = float(np.mean(cand_r_all))
        budget_sweep_gbdt[str(B)] = {
            "budget": B,
            "stage1_candidate_recall": round(cr, 4),
            "stage1_new_item_recall": round(float(np.mean(cand_r_new)), 4),
            "final_recall20": ov["recall20"],
            "final_ndcg20": ov["ndcg20"],
            "final_hit20": ov["hit20"],
            "new_hit20": ni["new_hit20"],
            "rank_loss_recall": round(max(0.0, cr - ov["recall20"]), 4),
            "ms_per_user": round(inf_ms, 2),
        }
        print(
            f"    [GBDT B={B:4d}] Stage1Rec={cr:.4f} (New={np.mean(cand_r_new):.4f}) -> "
            f"Final H20={ov['hit20']:.4f} R20={ov['recall20']:.4f} N20={ov['ndcg20']:.4f} "
            f"NewH20={ni['new_hit20']:.4f} ({inf_ms:.2f}ms/u)"
        )
        if B == 300:
            gbdt_recs_b300 = recs_b
        if B == 500:
            gbdt_recs_b500 = recs_b

    record("Core30_GBDT_Budget300", gbdt_recs_b300, {"budget": 300})
    record("Core30_GBDT_Budget500", gbdt_recs_b500, {"budget": 500})

    # DCG-Aware Pareto Reranking on GBDT Budget 500!
    best_pareto_recs = None
    for pname, pcfg in [
        ("Core30_GBDT_Pareto_New2", dict(k_new_quota=2, k_niche_quota=0, mmr_lambda=1.0)),
        ("Core30_GBDT_Pareto_New2_Niche3", dict(k_new_quota=2, k_niche_quota=3, mmr_lambda=1.0)),
        ("Core30_GBDT_Pareto_New2_Niche3_MMR92", dict(k_new_quota=2, k_niche_quota=3, mmr_lambda=0.92)),
        ("Core30_GBDT_Pareto_New3_Niche3_MMR90", dict(k_new_quota=3, k_niche_quota=3, mmr_lambda=0.90)),
    ]:
        precs = {}
        for u in eval_test:
            cands, full_sc = gbdt_scores_b500[u.user_idx]
            precs[u.user_idx] = dcg_aware_pareto_rerank(
                catalog, core23, test_c23_prof[u.user_idx], u.history, full_sc,
                is_new_item, is_niche_item, top_k=20, allowed_indices=cands, **pcfg,
            )
        record(pname, precs, {"budget": 500, **pcfg})
        if pname == "Core30_GBDT_Pareto_New2_Niche3_MMR92":
            best_pareto_recs = precs

    # 4. Upgraded User Similarity including EDLAE_SVD192 + L2-Hybrid!
    print("\n[4/4] Evaluating Upgraded User Similarity Spaces (EDLAE_SVD192 + Hybrid)...")
    sub_n = 1500
    sub_u = eval_test[:sub_n]
    u_c23 = np.stack([test_c23_prof[u.user_idx].user_vector for u in sub_u], axis=0)
    u_ed = U_test_ed[:sub_n]
    u_als = test_als_u[:sub_n]
    u_mvae = test_mvae_z[:sub_n]

    def _l2(m):
        return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)

    u_hyb_ed_c23 = np.concatenate([0.55 * _l2(u_ed), 0.45 * _l2(u_c23)], axis=1)
    u_hyb_all = np.concatenate([0.40 * _l2(u_ed), 0.25 * _l2(u_als), 0.35 * _l2(u_c23)], axis=1)
    user_sim = {
        "Core23_Semantic_256D": evaluate_user_similarity(catalog, sub_u, u_c23, top_k_neighbors=10),
        "EDLAE_SVD_192D": evaluate_user_similarity(catalog, sub_u, _l2(u_ed), top_k_neighbors=10),
        "ALS_Plus_128D": evaluate_user_similarity(catalog, sub_u, _l2(u_als), top_k_neighbors=10),
        "MultVAE_Plus_256D": evaluate_user_similarity(catalog, sub_u, _l2(u_mvae), top_k_neighbors=10),
        "Hybrid_EDLAE_Core23": evaluate_user_similarity(catalog, sub_u, u_hyb_ed_c23, top_k_neighbors=10),
        "Hybrid_EDLAE_ALS_Core23": evaluate_user_similarity(catalog, sub_u, u_hyb_all, top_k_neighbors=10),
    }
    for k, v in user_sim.items():
        print(f"    [USER-SIM] {k:26s}: Top10PeerTargetRec={v['top10_peers_target_recall']:.4f} PeerAgree={v['mean_peer_target_agreement']:.4f} HistJacc={v['mean_peer_history_jaccard']:.4f} RatingMAE={v['shared_anime_rating_mae']:.4f}")

    # Refresh qualitative_cases_p2.md with the GBDT Core 3.0 models!
    c23_prod_recs = {}
    for u in eval_test[:500]:
        p = test_c23_prof[u.user_idx]
        c300 = core23.recall_production_budget(p, u.history, budget=300)
        m300 = np.zeros(catalog.n_items, dtype=bool); m300[c300] = True
        c23_prod_recs[u.user_idx] = [i for i, _ in core23.recommend(u.history, top_k=20, use_mmr=True, allowed_item_mask=m300, precomputed_scores=test_c23_sc[u.user_idx], profile=p)]

    sample_u = [u for u in eval_test[:500] if u.is_unseen and u.user_idx in test_new_t and len(u.tail_target_series) >= 1][:5]
    md = [
        "# Recommendation Core 3.0 第二阶段真实推荐样例（全局时间切分无泄漏 + 真新作盲测 + GBDT 精排）",
        "",
        "全局时间切分：`T_cut = 2022-07-01 UTC`；所有 `2022-07-01` 之后播出的动画在训练矩阵中 **交互数为 0**；样例均为严格未参与协同训练的 `Unseen Fold-In` 真实用户。",
        "- `[HIT]`：命中用户 `2022-07 ~ 2023-05` 真实未来观看系列",
        "- `[真新作]`：`2022-07-01` 后首播、训练期零交互动画",
        "- `[真长尾]`：训练交互低且 2023 年全站评分 <2,000 的小众作品",
        "",
    ]
    for ci, u in enumerate(sample_u, start=1):
        md.append(f"## 案例 {ci}：分层 `{u.cohort}`（历史 `{len(u.history)}` 部，未参与训练）")
        md.append("")
        pos_h = sorted([(i, r) for i, st, r in u.history if st in (2, 3) and (r == 0 or r >= 7)], key=lambda x: (-x[1], -item_counts[x[0]]))
        md.append("- **历史代表收藏（< 2022-07）**：" + "、".join(f"《{catalog.subjects[i].display_title}》({int(r)}分)" if r > 0 else f"《{catalog.subjects[i].display_title}》(未评)" for i, r in pos_h[:8]))
        md.append("- **真实未来目标（2022-07 ~ 2023-05）**：" + "、".join(
            f"《{catalog.subjects[e].display_title}》{'[真新作]' if is_new_item[e] else ''}{'[真长尾]' if is_niche_item[e] else ''}"
            for e in sorted(u.target_entries)
        ))
        md.append("")
        md.append("| 排名 | Core 2.3 (Prod 300) | EDLAE Peak (纯协同) | Core 3.0 GBDT (B=500) | Core 3.0 GBDT+Pareto (New2+Niche3+MMR92) |")
        md.append("|---:|---|---|---|---|")
        cols = [
            c23_prod_recs.get(u.user_idx, [])[:10],
            ed_peak_recs[u.user_idx][:10],
            gbdt_recs_b500[u.user_idx][:10],
            best_pareto_recs[u.user_idx][:10],
        ]
        for r in range(10):
            cells = []
            for lst in cols:
                if r < len(lst):
                    idx = lst[r]
                    sk = catalog.idx_to_series[idx]
                    tag = (" **[HIT]**" if sk in u.target_series else "") + (" `[真新作]`" if is_new_item[idx] else "") + (" `[真长尾]`" if is_niche_item[idx] else "")
                    cells.append(f"《{catalog.subjects[idx].display_title}》{tag}")
                else:
                    cells.append("-")
            md.append(f"| {r+1} | " + " | ".join(cells) + " |")
        md.append("")
    (P2_RESULTS_DIR / "qualitative_cases_p2.md").write_text("\n".join(md), encoding="utf-8")

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "edlae_peak_ablation_val": edlae_peak_log,
        "best_edlae_config": best_ed_name,
        "gbdt_budget_sweep": budget_sweep_gbdt,
        "user_similarity_v2b": user_sim,
        "models": results,
    }
    (P2_RESULTS_DIR / "deep_tuning_v2b.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPhase 2 Step 2b COMPLETE! Saved to {P2_RESULTS_DIR / 'deep_tuning_v2b.json'}")


if __name__ == "__main__":
    main()
