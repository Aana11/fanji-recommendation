"""Phase 2 Step 2: Deep Optimization of EDLAE/EASE^R, ALS++, Mult-VAE++, Personalized Meta-Ranker,
True Untrained New-Item Evaluation, Bounded Recall Budgets, and Upgraded User Similarity.

Evaluates strictly on the Phase 2 Zero-Leakage Global Temporal Cutoff Benchmark (T_cut = 2022-07-01 UTC).
Outputs:
  - research/recommendation-core-v3/results/phase2/deep_models_and_hybrid.json
  - research/recommendation-core-v3/results/phase2/qualitative_cases_p2.md
"""
from __future__ import annotations

import json
import math
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .catalog import Catalog
from .config import RESULTS_DIR, SEED, WORK_DIR
from .evaluator import EvalUser, evaluate_predictions, is_cross_genre_item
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


def evaluate_p2_full(
    catalog: Catalog,
    users: Sequence[EvalUser],
    recs: Dict[int, List[int]],
    new_item_targets: Dict[int, Set[str]],
    is_new_item: np.ndarray,
    item_train_counts: np.ndarray,
    total_train_nnz: int,
) -> dict:
    """Extended Phase 2 evaluator reporting overall, split, cohort, TRUE untrained new-item, and true niche metrics."""
    base = evaluate_predictions(catalog, users, recs, item_train_counts, total_train_nnz, k_main=20)

    # True Untrained New-Item metrics (strictly 0 training edges!)
    new_u = 0
    new_hit20 = 0.0
    new_rec20 = 0.0
    new_ndcg20 = 0.0
    new_surfaced_sum = 0.0
    discounts = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))

    # Warm-only target metrics (aired < T_cut)
    warm_u = 0
    warm_hit20 = 0.0
    warm_rec20 = 0.0

    for u in users:
        r_list = recs.get(u.user_idx, [])[:20]
        r_sks = [catalog.idx_to_series[i] for i in r_list]
        r_set = set(r_sks)

        # Untrained new-item metrics
        nt = new_item_targets.get(u.user_idx)
        if nt:
            new_u += 1
            new_surfaced_sum += sum(1 for i in r_list if is_new_item[i])
            hits = [1 if sk in nt else 0 for sk in r_sks]
            h_cnt = sum(hits)
            if h_cnt > 0:
                new_hit20 += 1.0
            new_rec20 += h_cnt / len(nt)
            dcg = sum(h * discounts[p] for p, h in enumerate(hits))
            idcg = float(discounts[: min(20, len(nt))].sum())
            new_ndcg20 += dcg / idcg if idcg > 0 else 0.0

        # Warm targets
        wt = u.target_series - (nt or set())
        if wt:
            warm_u += 1
            wh = len(r_set & wt)
            if wh > 0:
                warm_hit20 += 1.0
            warm_rec20 += wh / len(wt)

    base["untrained_new_items"] = {
        "users_with_new_targets": new_u,
        "new_hit20": round(new_hit20 / max(1, new_u), 6),
        "new_recall20": round(new_rec20 / max(1, new_u), 6),
        "new_ndcg20": round(new_ndcg20 / max(1, new_u), 6),
        "mean_new_items_surfaced": round(new_surfaced_sum / max(1, new_u), 4),
    }
    base["warm_targets"] = {
        "users_with_warm_targets": warm_u,
        "warm_hit20": round(warm_hit20 / max(1, warm_u), 6),
        "warm_recall20": round(warm_rec20 / max(1, warm_u), 6),
    }
    return base


def top_tail_norm_row(scores: np.ndarray, valid_mask: np.ndarray, base_pct: float = 90.0) -> np.ndarray:
    out = np.zeros_like(scores, dtype=np.float32)
    vals = scores[valid_mask]
    if len(vals) < 10:
        return out
    lo = float(np.percentile(vals, base_pct))
    hi = float(vals.max())
    if hi - lo <= 1e-8:
        return out
    out[valid_mask] = np.clip((vals - lo) / (hi - lo), -0.2, 1.0).astype(np.float32)
    return out


def top_k_indices(scores: np.ndarray, valid_mask: np.ndarray, k: int) -> np.ndarray:
    sc = np.where(valid_mask, scores, -1e18)
    k_eff = min(k, len(sc))
    idx = np.argpartition(sc, -k_eff)[-k_eff:]
    return idx[np.argsort(-sc[idx], kind="mergesort")].astype(np.int32)


def multi_channel_recall_union(
    channels: List[Tuple[np.ndarray, int]],  # [(ordered_indices, channel_limit), ...]
    budget: int,
) -> np.ndarray:
    """Fair round-robin union across multiple recall channels capped at total `budget`."""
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


def extract_candidate_features(
    u: EvalUser,
    cands: np.ndarray,
    catalog: Catalog,
    edlae_sc: np.ndarray,
    mvae_sc: np.ndarray,
    als_sc: np.ndarray,
    als_br_sc: np.ndarray,
    c23_sc: np.ndarray,
    c23_prof,
    item_train_counts: np.ndarray,
    is_new_item: np.ndarray,
    tcut_bayes_q: np.ndarray,
    tcut_log_pop: np.ndarray,
) -> np.ndarray:
    """Extract 22 rich model + user-context + item-context + negative-penalty features for candidates."""
    n = len(cands)
    if n == 0:
        return np.zeros((0, 22), dtype=np.float32)

    valid_all = catalog.non_nsfw_mask.copy()
    for idx, _, _ in u.history:
        valid_all[idx] = False
    warm_v = valid_all & (~is_new_item) & (item_train_counts > 0)

    # Calibrated top-tail normalized scores + reciprocal ranks within candidate pool
    e_n = top_tail_norm_row(edlae_sc, warm_v)[cands]
    m_n = top_tail_norm_row(mvae_sc, valid_all)[cands]
    a_n = top_tail_norm_row(als_sc, warm_v)[cands]
    ab_n = top_tail_norm_row(als_br_sc, valid_all)[cands]
    c_n = top_tail_norm_row(c23_sc, valid_all)[cands]

    def rrf_rank(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(-arr, kind="mergesort")
        ranks = np.empty(n, dtype=np.float32)
        ranks[order] = np.arange(1, n + 1, dtype=np.float32)
        return 1.0 / (25.0 + ranks)

    e_rr = rrf_rank(edlae_sc[cands])
    m_rr = rrf_rank(mvae_sc[cands])
    a_rr = rrf_rank(als_br_sc[cands])
    c_rr = rrf_rank(c23_sc[cands])

    # Semantic direct similarities (global + recent)
    vecs = catalog.vectors[cands]
    sem_global = (vecs @ c23_prof.user_vector).astype(np.float32) if not c23_prof.cold_start else np.zeros(n, dtype=np.float32)
    sem_recent = ((vecs @ c23_prof.short_term) * c23_prof.recent_strength).astype(np.float32) if float(np.linalg.norm(c23_prof.short_term)) > 0.5 else np.zeros(n, dtype=np.float32)

    # Explicit negative-feedback max semantic similarity
    neg_idx = build_negative_vector(catalog.n_items, u.history)
    if len(neg_idx) > 0:
        neg_sim = (vecs @ catalog.vectors[neg_idx].T).max(axis=1).astype(np.float32)
    else:
        neg_sim = np.zeros(n, dtype=np.float32)

    # User context scalars
    hist_len = len(u.history)
    log_h = math.log1p(hist_len)
    is_cold_u = 1.0 if hist_len <= 14 else 0.0
    rated_ratio = sum(1 for _, _, r in u.history if r > 0) / max(1, hist_len)
    u_mean_pop = float(np.mean([tcut_log_pop[i] for i, _, _ in u.history])) if hist_len > 0 else 5.0

    # Item context arrays
    is_new = is_new_item[cands].astype(np.float32)
    log_cnt = np.log1p(item_train_counts[cands].astype(np.float32)) / 10.0
    q_val = tcut_bayes_q[cands]
    cg_flag = np.array([1.0 if is_cross_genre_item(catalog, int(i), u.dominant_tags) else 0.0 for i in cands], dtype=np.float32)

    # Personalized cross-feature interactions!
    cf_consensus = 0.45 * e_n + 0.35 * m_n + 0.20 * a_n
    inter_cold_c23 = is_cold_u * c_n
    inter_new_c23 = is_new * c_n
    inter_new_ab = is_new * ab_n
    inter_new_mvae = is_new * m_n
    inter_heavy_cf = (log_h / 5.0) * cf_consensus
    inter_pop_match = -np.abs((tcut_log_pop[cands] - u_mean_pop) / 4.0)

    X = np.column_stack([
        e_n, m_n, a_n, ab_n, c_n,
        e_rr, m_rr, a_rr, c_rr,
        sem_global, sem_recent, neg_sim,
        is_new, log_cnt, q_val, cg_flag,
        inter_cold_c23, inter_new_c23, inter_new_ab, inter_new_mvae,
        inter_heavy_cf, inter_pop_match,
    ]).astype(np.float32)
    return X


def controlled_quota_rerank(
    catalog: Catalog,
    core23: Core23ProdBudgetEngine,
    profile,
    history: List[Tuple[int, int, float]],
    raw_scores: np.ndarray,
    is_new_item: np.ndarray,
    is_niche_item: np.ndarray,
    top_k: int = 20,
    k_new_quota: int = 0,
    k_niche_quota: int = 0,
    mmr_lambda: float = 1.0,
    allowed_indices: Optional[np.ndarray] = None,
) -> List[int]:
    """Pareto-controlled reranker: guarantees minimum new-item & niche-item slots from TOP-SCORED candidates
    without corrupting global relevance order, plus optional gentle MMR diversification!"""
    mask = None
    if allowed_indices is not None:
        mask = np.zeros(catalog.n_items, dtype=bool)
        mask[allowed_indices] = True

    pool = catalog.collapse_and_filter_scores(raw_scores, history, top_k=120, exclude_wish=True, allowed_item_mask=mask)
    if not pool:
        return []

    chosen: List[Tuple[int, float]] = []
    chosen_ids: Set[int] = set()

    # 1. Reserve top-scored untrained new-item slots (if requested)
    if k_new_quota > 0:
        new_pool = [(i, sc) for i, sc in pool if is_new_item[i]]
        for i, sc in new_pool[:k_new_quota]:
            chosen.append((i, sc))
            chosen_ids.add(i)

    # 2. Reserve top-scored true-niche long-tail slots (BgmLikes ADR 0002 principle: zero relevance corruption!)
    if k_niche_quota > 0:
        niche_pool = [(i, sc) for i, sc in pool if is_niche_item[i] and (not is_new_item[i]) and i not in chosen_ids]
        for i, sc in niche_pool[:k_niche_quota]:
            chosen.append((i, sc))
            chosen_ids.add(i)

    # 3. Fill remaining slots from highest-scored candidates (with optional gentle MMR!)
    rem = [(i, sc) for i, sc in pool if i not in chosen_ids]
    need = top_k - len(chosen)
    if mmr_lambda < 0.999 and len(rem) > 1 and need > 0:
        vals = np.array([sc for _, sc in rem], dtype=np.float64)
        vmin, vmax = float(vals.min()), float(vals.max())
        scaled = [(i, float((sc - vmin) / max(1e-8, vmax - vmin))) for i, sc in rem]
        rem_sel = core23.mmr_diversify(scaled, profile, top_k=need, mmr_lambda=mmr_lambda)
        # Re-attach original scores for unified sorting
        sc_map = dict(rem)
        chosen.extend([(i, sc_map[i]) for i, _ in rem_sel])
    else:
        chosen.extend(rem[:need])

    # Place reserved slots cleanly interleaved (main top items first, quotas injected gently at ranks 5, 10, 14, 18 so MRR@20 stays maximal!)
    main_items = [(i, sc) for i, sc in chosen if i not in {x[0] for x in chosen[: k_new_quota + k_niche_quota]}]
    quota_items = chosen[: k_new_quota + k_niche_quota]
    if not quota_items:
        return [i for i, _ in chosen[:top_k]]

    # Sort main_items by score descending; inject quota_items at positions 4, 8, 12, 15, 17, 19
    main_items.sort(key=lambda x: -x[1])
    quota_items.sort(key=lambda x: -x[1])
    inject_positions = [4, 8, 12, 15, 17, 19]
    final_list: List[int] = []
    m_ptr = 0
    q_ptr = 0
    for pos in range(top_k):
        if q_ptr < len(quota_items) and pos in inject_positions:
            final_list.append(quota_items[q_ptr][0])
            q_ptr += 1
        elif m_ptr < len(main_items):
            final_list.append(main_items[m_ptr][0])
            m_ptr += 1
        elif q_ptr < len(quota_items):
            final_list.append(quota_items[q_ptr][0])
            q_ptr += 1
    return final_list[:top_k]


def main() -> None:
    P2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Phase 2 Step 2: Zero-Leakage Deep Algorithm Optimization (device={device}) ===")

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

    print(f"  Train: {train_w.shape[0]:,} users x {train_w.shape[1]:,} items ({total_nnz:,} nnz)")
    print(f"  Val: {len(eval_val):,} users ({len(val_new_t)} w/ untrained new targets) | "
          f"Test: {len(eval_test):,} users ({len(test_new_t)} w/ untrained new targets)")

    results: Dict[str, dict] = {}
    ablations: Dict[str, dict] = {}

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

    # ------------------------------------------------------------------
    # [1/7] T_cut-Safe Production Baselines (Exact Full vs Exact 300-Budget!)
    # ------------------------------------------------------------------
    print("\n[1/7] Zero-Leakage T_cut-Safe Baselines (Core 2.3 Exact vs Core 2.3 Production 300-Budget)...")
    pop_tcut = tcut_log_pop * tcut_bayes_q
    pop_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(pop_tcut, u.history, top_k=20)] for u in eval_test}
    record("Popularity_TcutSafe", pop_recs, {"zero_2026_leakage": True})

    core23 = Core23ProdBudgetEngine(catalog, tcut_bayes_q, tcut_votes)
    val_c23_prof, val_c23_sc = {}, {}
    for u in eval_val:
        p = core23.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        val_c23_prof[u.user_idx] = p
        val_c23_sc[u.user_idx] = core23.score_all_tcut(p, seed=SEED)

    test_c23_prof, test_c23_sc = {}, {}
    c23_exact_recs, c23_prod300_recs = {}, {}
    c23_prod300_cand_hits = 0
    for u in eval_test:
        p = core23.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        sc = core23.score_all_tcut(p, seed=SEED)
        test_c23_prof[u.user_idx] = p
        test_c23_sc[u.user_idx] = sc
        c23_exact_recs[u.user_idx] = [i for i, _ in core23.recommend(u.history, top_k=20, use_mmr=True, precomputed_scores=sc, profile=p)]

        # True Production 300-candidate MultiChannelRecall budget!
        cands300 = core23.recall_production_budget(p, u.history, budget=300)
        if any(catalog.idx_to_series[i] in u.target_series for i in cands300):
            c23_prod300_cand_hits += 1
        mask300 = np.zeros(catalog.n_items, dtype=bool)
        mask300[cands300] = True
        c23_prod300_recs[u.user_idx] = [i for i, _ in core23.recommend(u.history, top_k=20, use_mmr=True, allowed_item_mask=mask300, precomputed_scores=sc, profile=p)]

    record("Core23_ExactFull_TcutSafe", c23_exact_recs, {"budget": "full"})
    record("Core23_ProdBudget300_TcutSafe", c23_prod300_recs, {"budget": 300, "candidate_hit_rate": round(c23_prod300_cand_hits / len(eval_test), 4)})

    # ------------------------------------------------------------------
    # [2/7] EASE^R vs EDLAE (Dropout-Regularized EASE) + Time-Decay + Compression!
    # ------------------------------------------------------------------
    print("\n[2/7] Deep Exploration: EASE^R vs EDLAE (p-sweep, unweighted vs 3y-decay, compression)...")
    edlae_val_log = {}
    best_edlae = None
    best_edlae_ndcg = -1.0
    best_edlae_name = ""

    edlae_grid = [
        ("EASE_unw_lam800", train_w, 800.0, 0.0),
        ("EASE_decay3y_lam400", train_d3, 400.0, 0.0),
        ("EDLAE_unw_p0.20_l400", train_w, 400.0, 0.20),
        ("EDLAE_unw_p0.35_l300", train_w, 300.0, 0.35),
        ("EDLAE_decay3y_p0.20_l250", train_d3, 250.0, 0.20),
        ("EDLAE_decay3y_p0.35_l200", train_d3, 200.0, 0.35),
        ("EDLAE_decay3y_p0.50_l150", train_d3, 150.0, 0.50),
    ]
    val_hists = [u.history for u in eval_val]
    test_hists = [u.history for u in eval_test]

    for cname, mat, lam, dp in edlae_grid:
        m = EDLAEModel(n_items=catalog.n_items, reg_lambda=lam, dropout_p=dp, min_item_interactions=5, device=device).fit(mat)
        vsc = m.score_batch(val_hists, mode="full")
        vrecs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(vsc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_val)}
        vres = evaluate_p2_full(catalog, eval_val, vrecs, val_new_t, is_new_item, item_counts, total_nnz)
        ov = vres["overall"]
        edlae_val_log[cname] = {"ndcg20": ov["ndcg20"], "recall20": ov["recall20"], "niche_rec20": ov["long_tail_recall20"], "cov20": ov["catalog_coverage20"], "train_sec": round(m.train_time_sec, 2)}
        print(f"    [VAL] {cname:26s}: NDCG@20={ov['ndcg20']:.4f} Rec@20={ov['recall20']:.4f} Niche={ov['long_tail_recall20']:.4f} Cov={ov['catalog_coverage20']:.4f} ({m.train_time_sec:.1f}s)")
        if ov["ndcg20"] > best_edlae_ndcg:
            best_edlae_ndcg = ov["ndcg20"]
            best_edlae = m
            best_edlae_name = cname
        else:
            del m

    ablations["EDLAE_vs_EASE"] = edlae_val_log
    # Also evaluate vanilla unweighted EASE^R on Test for direct comparison
    ease_vanilla = EDLAEModel(n_items=catalog.n_items, reg_lambda=800.0, dropout_p=0.0, min_item_interactions=5, device=device).fit(train_w)
    ev_sc = ease_vanilla.score_batch(test_hists, mode="full")
    ev_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(ev_sc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    record("EASE_R_Unweighted_Tcut", ev_recs, {"train_sec": round(ease_vanilla.train_time_sec, 2)})
    del ease_vanilla, ev_sc

    # Evaluate Best EDLAE (Full, Negative-Penalty, Pos+Neg Compressed, and LowRank+Sparse Compressed!)
    comp_sizes = best_edlae.build_compressed_variants(top_pos=150, top_neg=50, svd_rank=192, res_topk=80)
    print(f"    Best EDLAE ({best_edlae_name}) compression sizes: {comp_sizes}")

    val_edlae_sc = best_edlae.score_batch(val_hists, mode="full")
    test_edlae_sc = best_edlae.score_batch(test_hists, mode="full")
    edlae_full_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_edlae_sc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    record("EDLAE_Best_Full", edlae_full_recs, {"best_config": best_edlae_name, **comp_sizes})

    # Test explicit negative feedback subtraction in EDLAE
    test_edlae_neg_sc = best_edlae.score_batch(test_hists, mode="full", neg_penalty=0.25)
    edlae_neg_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_edlae_neg_sc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    record("EDLAE_Best_WithNegPenalty", edlae_neg_recs, {"neg_penalty": 0.25})
    del test_edlae_neg_sc

    # Test compressed EDLAE variants!
    test_edlae_pn_sc = best_edlae.score_batch(test_hists, mode="posneg")
    edlae_pn_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_edlae_pn_sc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    record("EDLAE_Compressed_Pos150Neg50", edlae_pn_recs, {"fp16_mb": comp_sizes["posneg_fp16_mb"]})
    del test_edlae_pn_sc

    test_edlae_lr_sc = best_edlae.score_batch(test_hists, mode="lowrank_sparse")
    edlae_lr_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_edlae_lr_sc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    record("EDLAE_Compressed_LowRank192_Res80", edlae_lr_recs, {"fp16_mb": comp_sizes["lowrank_plus_sparse_fp16_mb"]})
    del test_edlae_lr_sc
    del best_edlae

    # ------------------------------------------------------------------
    # [3/7] ALS++ Deep Exploration + EmbeddingGemma Zero-Shot Content Bridge!
    # ------------------------------------------------------------------
    print("\n[3/7] Deep Exploration: ALS++ (Degree-Scaled Reg, Log-Conf, d=128/256, Decay, Content-Bridge)...")
    als_val_log = {}
    best_als = None
    best_als_ndcg = -1.0
    best_als_name = ""

    als_grid = [
        ("ALS_d128_unw_std", train_w, dict(factors=128, regularization=0.10, deg_reg_power=0.0, alpha=15.0, log_conf=False)),
        ("ALS_d128_d3y_log_deg0.35", train_d3, dict(factors=128, regularization=0.06, deg_reg_power=0.35, alpha=20.0, log_conf=True)),
        ("ALS_d256_unw_log_deg0.35", train_w, dict(factors=256, regularization=0.08, deg_reg_power=0.35, alpha=20.0, log_conf=True)),
        ("ALS_d256_d3y_log_deg0.35", train_d3, dict(factors=256, regularization=0.06, deg_reg_power=0.35, alpha=20.0, log_conf=True)),
        ("ALS_d256_d3y_log_deg0.50", train_d3, dict(factors=256, regularization=0.04, deg_reg_power=0.50, alpha=25.0, log_conf=True)),
    ]
    for cname, mat, cfg in als_grid:
        m = ALSPlusModel(n_items=catalog.n_items, iterations=14, seed=SEED, device=device, **cfg).fit(mat, content_vecs=catalog.vectors)
        vsc, _ = m.score_batch(val_hists, use_content_bridge=False)
        vrecs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(vsc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_val)}
        ov = evaluate_p2_full(catalog, eval_val, vrecs, val_new_t, is_new_item, item_counts, total_nnz)["overall"]
        als_val_log[cname] = {"ndcg20": ov["ndcg20"], "recall20": ov["recall20"], "niche_rec20": ov["long_tail_recall20"], "cov20": ov["catalog_coverage20"], "train_sec": round(m.train_time_sec, 2)}
        print(f"    [VAL] {cname:26s}: NDCG@20={ov['ndcg20']:.4f} Rec@20={ov['recall20']:.4f} Niche={ov['long_tail_recall20']:.4f} Cov={ov['catalog_coverage20']:.4f} ({m.train_time_sec:.1f}s)")
        if ov["ndcg20"] > best_als_ndcg:
            best_als_ndcg = ov["ndcg20"]
            best_als = m
            best_als_name = cname
        else:
            del m

    ablations["ALS_Plus"] = als_val_log
    val_als_sc, _ = best_als.score_batch(val_hists, use_content_bridge=False)
    val_als_br_sc, _ = best_als.score_batch(val_hists, use_content_bridge=True)
    test_als_sc, test_als_u = best_als.score_batch(test_hists, use_content_bridge=False)
    test_als_br_sc, _ = best_als.score_batch(test_hists, use_content_bridge=True)

    als_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_als_sc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    als_br_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_als_br_sc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    record("ALS_Plus_WarmOnly", als_recs, {"best_config": best_als_name, "factors": best_als.factors, "fp16_mb": round(best_als.item_factors.size * 2 / (1024 * 1024), 2)})
    record("ALS_Plus_ContentBridged", als_br_recs, {"best_config": best_als_name, "content_bridge": True, "fp16_mb": round(best_als.item_factors.size * 2 / (1024 * 1024), 2)})
    del best_als

    # ------------------------------------------------------------------
    # [4/7] Mult-VAE++ Deep Exploration (Dual Pos/Neg + Cosine Decoder + Content Bridge!)
    # ------------------------------------------------------------------
    print("\n[4/7] Deep Exploration: Mult-VAE++ (Dual Pos/Neg Input, LayerNorm/SiLU, Cosine Decoder, Content Bridge)...")
    mvae_val_log = {}
    best_mvae = None
    best_mvae_ndcg = -1.0
    best_mvae_name = ""

    mvae_grid = [
        ("MultVAEpp_unw_d256_tau0.12", train_w, dict(hidden_dim=768, latent_dim=256, tau=0.12, epochs=28, use_neg_channel=True)),
        ("MultVAEpp_d3y_d256_tau0.12", train_d3, dict(hidden_dim=768, latent_dim=256, tau=0.12, epochs=28, use_neg_channel=True)),
        ("MultVAEpp_d3y_d256_tau0.18", train_d3, dict(hidden_dim=768, latent_dim=256, tau=0.18, epochs=28, use_neg_channel=True)),
        ("MultVAEpp_d3y_noNeg_tau0.12", train_d3, dict(hidden_dim=768, latent_dim=256, tau=0.12, epochs=28, use_neg_channel=False)),
    ]
    for cname, mat, cfg in mvae_grid:
        m = MultVAEPlusModel(n_items=catalog.n_items, seed=SEED, device=device, **cfg).fit(mat, train_ui_neg=train_neg, content_vecs=catalog.vectors)
        vsc, _ = m.score_batch(val_hists, use_content_bridge=False)
        vrecs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(vsc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_val)}
        ov = evaluate_p2_full(catalog, eval_val, vrecs, val_new_t, is_new_item, item_counts, total_nnz)["overall"]
        mvae_val_log[cname] = {"ndcg20": ov["ndcg20"], "recall20": ov["recall20"], "niche_rec20": ov["long_tail_recall20"], "cov20": ov["catalog_coverage20"], "train_sec": round(m.train_time_sec, 2)}
        print(f"    [VAL] {cname:28s}: NDCG@20={ov['ndcg20']:.4f} Rec@20={ov['recall20']:.4f} Niche={ov['long_tail_recall20']:.4f} Cov={ov['catalog_coverage20']:.4f} ({m.train_time_sec:.1f}s)")
        if ov["ndcg20"] > best_mvae_ndcg:
            best_mvae_ndcg = ov["ndcg20"]
            best_mvae = m
            best_mvae_name = cname
        else:
            del m

    ablations["MultVAE_Plus"] = mvae_val_log
    val_mvae_sc, _ = best_mvae.score_batch(val_hists, use_content_bridge=True)
    test_mvae_warm_sc, test_mvae_z = best_mvae.score_batch(test_hists, use_content_bridge=False)
    test_mvae_br_sc, _ = best_mvae.score_batch(test_hists, use_content_bridge=True)

    mvae_warm_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_mvae_warm_sc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    mvae_br_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_mvae_br_sc[pos], u.history, top_k=20)] for pos, u in enumerate(eval_test)}
    record("MultVAE_Plus_WarmOnly", mvae_warm_recs, {"best_config": best_mvae_name, "fp16_mb": round(best_mvae.storage_bytes(fp16=True) / (1024 * 1024), 2), "train_sec": round(best_mvae.train_time_sec, 2)})
    record("MultVAE_Plus_ContentBridged", mvae_br_recs, {"best_config": best_mvae_name, "content_bridge": True, "fp16_mb": round(best_mvae.storage_bytes(fp16=True) / (1024 * 1024), 2)})
    del best_mvae, test_mvae_warm_sc

    # ------------------------------------------------------------------
    # [5/7] Model Complementarity Analysis (Jaccard@20 & Oracle Union Recall@20)
    # ------------------------------------------------------------------
    print("\n[5/7] Model Complementarity Analysis (Pairwise Jaccard@20 & Oracle Union Recall@20)...")
    comp_models = {
        "EDLAE": edlae_full_recs,
        "MultVAEpp": mvae_warm_recs,
        "ALSpp": als_recs,
        "Core23": c23_exact_recs,
    }
    mnames = list(comp_models.keys())
    jacc_matrix: Dict[str, Dict[str, float]] = {}
    for m1 in mnames:
        jacc_matrix[m1] = {}
        for m2 in mnames:
            js = []
            for u in eval_test:
                s1 = set(comp_models[m1][u.user_idx][:20])
                s2 = set(comp_models[m2][u.user_idx][:20])
                uni = len(s1 | s2)
                js.append(len(s1 & s2) / uni if uni > 0 else 0.0)
            jacc_matrix[m1][m2] = round(float(np.mean(js)), 4)

    # Oracle union recall across top-20 of each model
    oracle_rec_all, oracle_rec_new = [], []
    for u in eval_test:
        union_sks = set()
        for mn in mnames:
            for i in comp_models[mn][u.user_idx][:20]:
                union_sks.add(catalog.idx_to_series[i])
        oracle_rec_all.append(len(union_sks & u.target_series) / len(u.target_series))
        if u.user_idx in test_new_t:
            nt = test_new_t[u.user_idx]
            oracle_rec_new.append(len(union_sks & nt) / len(nt))
    complementarity = {
        "pairwise_jaccard20": jacc_matrix,
        "oracle_4model_union_recall20": round(float(np.mean(oracle_rec_all)), 4),
        "oracle_4model_union_new_item_recall20": round(float(np.mean(oracle_rec_new)), 4),
    }
    print(f"    Pairwise Jaccard@20: {jacc_matrix}")
    print(f"    Oracle 4-Model Top-20 Union Recall: All={complementarity['oracle_4model_union_recall20']:.4f}, NewItems={complementarity['oracle_4model_union_new_item_recall20']:.4f}")

    # ------------------------------------------------------------------
    # [6/7] Two-Stage Personalized Meta-Ranker + Bounded Recall Budget Sweep + Pareto Reranking!
    # ------------------------------------------------------------------
    print("\n[6/7] Training Personalized Context-Aware Stacking Meta-Ranker (Val) & Recall Budget Sweep (Test)...")

    def build_stage1_cands(u: EvalUser, e_sc, m_sc, a_sc, c_sc, budget: int) -> np.ndarray:
        valid_all = catalog.non_nsfw_mask.copy()
        for idx, _, _ in u.history:
            valid_all[idx] = False
        warm_v = valid_all & (~is_new_item) & (item_counts > 0)
        new_v = valid_all & is_new_item

        # 5 complementary recall channels: EDLAE, MultVAE++, ALS++, Core23(all), Core23(untrained new items)!
        ch_e = top_k_indices(e_sc, warm_v, max(120, budget // 2))
        ch_m = top_k_indices(m_sc, warm_v, max(100, budget // 2))
        ch_a = top_k_indices(a_sc, valid_all, max(80, budget // 3))
        ch_c = top_k_indices(c_sc, valid_all, max(80, budget // 3))
        ch_new = top_k_indices(0.6 * c_sc + 0.4 * top_tail_norm_row(a_sc, new_v), new_v, max(40, budget // 6))

        # Proportional channel quotas summing to >= budget via round-robin
        return multi_channel_recall_union(
            [
                (ch_e, int(budget * 0.40)),
                (ch_m, int(budget * 0.30)),
                (ch_a, int(budget * 0.25)),
                (ch_c, int(budget * 0.20)),
                (ch_new, int(budget * 0.15)),
            ],
            budget=budget,
        )

    # Assemble training matrix for Meta-Ranker from the 1,000 disjoint Validation users (budget=500)!
    X_val_list, y_val_list = [], []
    for pos, u in enumerate(eval_val):
        cands = build_stage1_cands(u, val_edlae_sc[pos], val_mvae_sc[pos], val_als_br_sc[pos], val_c23_sc[u.user_idx], budget=500)
        feats = extract_candidate_features(
            u, cands, catalog, val_edlae_sc[pos], val_mvae_sc[pos], val_als_sc[pos], val_als_br_sc[pos],
            val_c23_sc[u.user_idx], val_c23_prof[u.user_idx], item_counts, is_new_item, tcut_bayes_q, tcut_log_pop,
        )
        labels = np.array([1 if catalog.idx_to_series[i] in u.target_series else 0 for i in cands], dtype=np.int32)
        X_val_list.append(feats)
        y_val_list.append(labels)

    X_meta_tr = np.vstack(X_val_list)
    y_meta_tr = np.concatenate(y_val_list)
    scaler = StandardScaler()
    X_meta_tr_s = scaler.fit_transform(X_meta_tr)
    meta_clf = LogisticRegression(C=0.2, max_iter=500, class_weight="balanced", random_state=SEED)
    meta_clf.fit(X_meta_tr_s, y_meta_tr)
    feat_names = [
        "edlae_norm", "mvae_norm", "als_norm", "als_bridge_norm", "c23_norm",
        "edlae_rr", "mvae_rr", "als_rr", "c23_rr",
        "sem_global", "sem_recent", "neg_dislike_sim",
        "is_new_item", "log_item_cnt", "tcut_quality", "cross_genre_flag",
        "cold_u_x_c23", "new_item_x_c23", "new_item_x_als_br", "new_item_x_mvae",
        "heavy_u_x_cf", "user_item_pop_match",
    ]
    meta_weights = {fn: round(float(w), 4) for fn, w in zip(feat_names, meta_clf.coef_[0])}
    print(f"    Trained Meta-Ranker on {len(y_meta_tr):,} val candidates ({int(y_meta_tr.sum()):,} positives)")
    print(f"    Top learned feature weights: {dict(sorted(meta_weights.items(), key=lambda x: -abs(x[1]))[:8])}")

    # Recall Budget Sweep on Test Users: B in {100, 200, 300 (Fanji Prod!), 500, 1000}
    budget_sweep = {}
    meta_scores_b500: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}  # user_idx -> (cands, scores)
    meta_recs_b300, meta_recs_b500 = {}, {}

    for B in (100, 200, 300, 500, 1000):
        cand_rec_all, cand_rec_new = [], []
        recs_b: Dict[int, List[int]] = {}
        t_inf = time.perf_counter()
        for pos, u in enumerate(eval_test):
            cands = build_stage1_cands(u, test_edlae_sc[pos], test_mvae_br_sc[pos], test_als_br_sc[pos], test_c23_sc[u.user_idx], budget=B)
            c_sks = {catalog.idx_to_series[i] for i in cands}
            cand_rec_all.append(len(c_sks & u.target_series) / len(u.target_series))
            if u.user_idx in test_new_t:
                nt = test_new_t[u.user_idx]
                cand_rec_new.append(len(c_sks & nt) / len(nt))

            feats = extract_candidate_features(
                u, cands, catalog, test_edlae_sc[pos], test_mvae_br_sc[pos], test_als_sc[pos], test_als_br_sc[pos],
                test_c23_sc[u.user_idx], test_c23_prof[u.user_idx], item_counts, is_new_item, tcut_bayes_q, tcut_log_pop,
            )
            sc_cands = meta_clf.decision_function(scaler.transform(feats)).astype(np.float32)
            full_sc = np.full(catalog.n_items, -1e9, dtype=np.float32)
            full_sc[cands] = sc_cands
            if B == 500:
                meta_scores_b500[u.user_idx] = (cands, full_sc)
            recs_b[u.user_idx] = [i for i, _ in catalog.collapse_and_filter_scores(full_sc, u.history, top_k=20)]

        inf_ms = (time.perf_counter() - t_inf) * 1000.0 / len(eval_test)
        res_b = evaluate_p2_full(catalog, eval_test, recs_b, test_new_t, is_new_item, item_counts, total_nnz)
        ov = res_b["overall"]
        ni = res_b["untrained_new_items"]
        cand_r = float(np.mean(cand_rec_all))
        rank_loss = max(0.0, cand_r - ov["recall20"])
        budget_sweep[str(B)] = {
            "budget": B,
            "stage1_candidate_recall": round(cand_r, 4),
            "stage1_new_item_recall": round(float(np.mean(cand_rec_new)), 4),
            "final_recall20": ov["recall20"],
            "final_ndcg20": ov["ndcg20"],
            "final_hit20": ov["hit20"],
            "new_hit20": ni["new_hit20"],
            "rank_loss_recall": round(rank_loss, 4),
            "ms_per_user": round(inf_ms, 2),
        }
        print(
            f"    [BUDGET B={B:4d}] Stage1Rec={cand_r:.4f} (New={np.mean(cand_rec_new):.4f}) -> "
            f"Final NDCG@20={ov['ndcg20']:.4f} Rec@20={ov['recall20']:.4f} NewHit@20={ni['new_hit20']:.4f} "
            f"RankLoss={rank_loss:.4f} ({inf_ms:.2f}ms/u)"
        )
        if B == 300:
            meta_recs_b300 = recs_b
        if B == 500:
            meta_recs_b500 = recs_b

    record("Hybrid_MetaRanker_Budget300", meta_recs_b300, {"budget": 300, "learned_stacking": True})
    record("Hybrid_MetaRanker_Budget500", meta_recs_b500, {"budget": 500, "learned_stacking": True})

    # Stage 3: Controlled Pareto Reranking Variants (on Budget 500 Meta-Ranker!)
    pareto_configs = [
        ("Core30_Pareto_New2", dict(k_new_quota=2, k_niche_quota=0, mmr_lambda=1.0)),
        ("Core30_Pareto_New2_Niche3", dict(k_new_quota=2, k_niche_quota=3, mmr_lambda=1.0)),
        ("Core30_Pareto_New2_Niche3_MMR90", dict(k_new_quota=2, k_niche_quota=3, mmr_lambda=0.90)),
        ("Core30_Pareto_New3_Niche4_MMR85", dict(k_new_quota=3, k_niche_quota=4, mmr_lambda=0.85)),
    ]
    pareto_best_recs = None
    for pname, pcfg in pareto_configs:
        precs = {}
        for u in eval_test:
            cands, full_sc = meta_scores_b500[u.user_idx]
            precs[u.user_idx] = controlled_quota_rerank(
                catalog, core23, test_c23_prof[u.user_idx], u.history, full_sc,
                is_new_item, is_niche_item, top_k=20, allowed_indices=cands, **pcfg,
            )
        record(pname, precs, {"budget": 500, **pcfg})
        if pname == "Core30_Pareto_New2_Niche3_MMR90":
            pareto_best_recs = precs

    # ------------------------------------------------------------------
    # [7/7] Upgraded User Similarity Evaluation & Phase 2 Qualitative Cases!
    # ------------------------------------------------------------------
    print("\n[7/7] Evaluating Upgraded User Similarity Spaces & Generating Phase 2 Qualitative Cases...")
    sub_n = 1500
    sub_u = eval_test[:sub_n]
    u_c23 = np.stack([test_c23_prof[u.user_idx].user_vector for u in sub_u], axis=0)
    u_als = test_als_u[:sub_n]
    u_mvae = test_mvae_z[:sub_n]

    def _l2(m):
        return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)

    u_hyb_all = np.concatenate([0.50 * _l2(u_mvae), 0.30 * _l2(u_als), 0.20 * _l2(u_c23)], axis=1)
    user_sim_p2 = {
        "Core23_Semantic_256D": evaluate_user_similarity(catalog, sub_u, u_c23, top_k_neighbors=10),
        "ALS_Plus_256D": evaluate_user_similarity(catalog, sub_u, u_als, top_k_neighbors=10),
        "MultVAE_Plus_Latent256D": evaluate_user_similarity(catalog, sub_u, u_mvae, top_k_neighbors=10),
        "Hybrid_MultVAE_ALS_C23": evaluate_user_similarity(catalog, sub_u, u_hyb_all, top_k_neighbors=10),
    }
    for k, v in user_sim_p2.items():
        print(f"    [USER-SIM-P2] {k:26s}: Top10PeerTargetRec={v['top10_peers_target_recall']:.4f} PeerAgree={v['mean_peer_target_agreement']:.4f} HistJacc={v['mean_peer_history_jaccard']:.4f} RatingMAE={v['shared_anime_rating_mae']:.4f}")

    # Export qualitative Phase 2 cases highlighting TRUE UNTRAINED NEW-ITEM hits & Niche discoveries!
    unseen_with_new = [u for u in eval_test if u.is_unseen and u.user_idx in test_new_t and len(u.tail_target_series) >= 1]
    md = [
        "# Recommendation Core 3.0 第二阶段真实推荐样例（全局时间切分无泄漏 + 真新作盲测）",
        "",
        "全局时间切分：`T_cut = 2022-07-01 UTC`；所有 `2022-07-01` 之后播出的动画在训练矩阵中 **交互数为 0**；样例均为严格未参与协同训练的 `Unseen Fold-In` 真实用户。",
        "- `[HIT]`：命中用户 `2022-07 ~ 2023-05` 真实未来观看系列",
        "- `[真新作]`：`2022-07-01` 后首播、训练期零交互动画",
        "- `[真长尾]`：训练交互低且 2023 年全站评分 <2,000 的小众作品",
        "",
    ]
    sample_cases = unseen_with_new[:5]
    for ci, u in enumerate(sample_cases, start=1):
        nt = test_new_t.get(u.user_idx, set())
        md.append(f"## 案例 {ci}：分层 `{u.cohort}`（历史 `{len(u.history)}` 部，未参与训练）")
        md.append("")
        pos_h = sorted([(i, r) for i, st, r in u.history if st in (2, 3) and (r == 0 or r >= 7)], key=lambda x: (-x[1], -item_counts[x[0]]))
        md.append("- **历史代表收藏（< 2022-07）**：" + "、".join(f"《{catalog.subjects[i].display_title}》({int(r)}分)" if r > 0 else f"《{catalog.subjects[i].display_title}》(未评)" for i, r in pos_h[:8]))
        md.append("- **真实未来目标（2022-07 ~ 2023-05）**：" + "、".join(
            f"《{catalog.subjects[e].display_title}》{'[真新作]' if is_new_item[e] else ''}{'[真长尾]' if is_niche_item[e] else ''}"
            for e in sorted(u.target_entries)
        ))
        md.append("")
        md.append("| 排名 | Core 2.3 (Prod 300) | EDLAE (纯协同) | Mult-VAE++ (带内容桥) | Core 3.0 MetaRanker (B=500) | Core 3.0 Pareto (New2+Niche3+MMR) |")
        md.append("|---:|---|---|---|---|---|")
        cols = [
            c23_prod300_recs[u.user_idx][:10],
            edlae_full_recs[u.user_idx][:10],
            mvae_br_recs[u.user_idx][:10],
            meta_recs_b500[u.user_idx][:10],
            pareto_best_recs[u.user_idx][:10],
        ]
        for rk in range(10):
            row = [str(rk + 1)]
            for lst in cols:
                if rk < len(lst):
                    idx = lst[rk]
                    s = catalog.subjects[idx]
                    tags = []
                    if catalog.idx_to_series[idx] in u.target_series:
                        tags.append("**[HIT]**")
                    if is_new_item[idx]:
                        tags.append("[真新作]")
                    elif is_niche_item[idx]:
                        tags.append("[真长尾]")
                    row.append(f"{' '.join(tags)} 《{s.display_title}》 ({s.date[:7] or '—'})".strip())
                else:
                    row.append("—")
            md.append("| " + " | ".join(row) + " |")
        md.append("")

    (P2_RESULTS_DIR / "qualitative_cases_p2.md").write_text("\n".join(md), encoding="utf-8")

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "protocol": "global-temporal-cutoff-zero-leakage (T_cut=2022-07-01)",
        "models": results,
        "validation_ablations": ablations,
        "complementarity": complementarity,
        "meta_ranker_weights": meta_weights,
        "recall_budget_sweep": budget_sweep,
        "user_similarity_p2": user_sim_p2,
    }
    out_p = P2_RESULTS_DIR / "deep_models_and_hybrid.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPhase 2 Step 2 COMPLETE! Saved to {out_p}")


if __name__ == "__main__":
    main()
