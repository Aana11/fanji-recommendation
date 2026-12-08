"""Phase 2 Step 2c: Bulletproof Fair-Universe (air_date <= 2023-05-07) Ablation of Pure-Signal vs Seasonal-Recency GBDT.

Eliminates the subtle future-catalog artifact discovered during Step 2b auditing:
  - In a 2022-07-01 .. 2023-05-07 evaluation window, anime premiered in 2024-2026 did NOT exist yet!
  - Restricts ALL models identically to `exists_mask = non_nsfw & (date == "" or date <= "2023-05-07")`.
  - Cleanly separates:
      (A) Pure Multi-Model Stacking (GBDT_PureSignal: ZERO release-date / is_new / count features!)
      (B) Real-World Seasonal-Recency Stacking (GBDT_SeasonalAware: adds production-available `anime_age_years`
          relative to evaluation time, fairly compared against Core 2.3 & MultVAE++ on the exact same universe!)
  - Evaluates Recall Budgets B in {100, 200, 300, 500, 1000} and DCG-Aware Pareto Reranking with consistent
    franchise-collapse semantics.

Outputs:
  - research/recommendation-core-v3/results/phase2/fair_universe_ablation.json
  - research/recommendation-core-v3/results/phase2/qualitative_cases_p2.md (bulletproof fair cases!)
"""
from __future__ import annotations

import json
import math
import pickle
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from .catalog import Catalog
from .config import RESULTS_DIR, SEED, WORK_DIR
from .evaluator import EvalUser, is_cross_genre_item
from .models.cf_neighborhood import build_user_vector
from .p2_02_deep_experiments import (
    evaluate_p2_full,
    multi_channel_recall_union,
    top_k_indices,
    top_tail_norm_row,
)
from .p2_02b_ranker_and_tuning import dcg_aware_pareto_rerank, fit_edlae_svd_content_bridge
from .p2_models_advanced import (
    ALSPlusModel,
    Core23ProdBudgetEngine,
    EDLAEModel,
    MultVAEPlusModel,
    build_negative_vector,
)

P2_DATASET_DIR = WORK_DIR / "dataset_p2_temporal"
P2_RESULTS_DIR = RESULTS_DIR / "phase2"
TEST_END_STR = "2023-05-07"
TEST_END_TS = int(datetime(2023, 5, 7, tzinfo=timezone.utc).timestamp())


def parse_air_age_years(date_str: str, ref_ts: int = TEST_END_TS) -> float:
    """Return anime age in years relative to ref_ts (strictly >= 0 for existing anime)."""
    if not date_str or len(date_str) < 4 or not date_str[:4].isdigit():
        return 8.0
    try:
        parts = date_str.split("-")
        y = int(parts[0])
        m = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 6
        d = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 15
        m = min(12, max(1, m))
        d = min(28, max(1, d))
        ts = int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())
        return max(0.0, (ref_ts - ts) / (365.25 * 86400.0))
    except Exception:
        return 8.0


def extract_fair_features(
    u: EvalUser,
    cands: np.ndarray,
    catalog: Catalog,
    exists_mask: np.ndarray,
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
    air_age_years: np.ndarray,
    include_seasonal_meta: bool,
) -> np.ndarray:
    """Extract clean non-collinear features.
    When include_seasonal_meta=False: ZERO air_date / is_new / log_cnt features (100% pure model stacking!).
    When include_seasonal_meta=True: adds production-available `air_age_years`, `is_new`, `log_cnt`.
    """
    n = len(cands)
    n_cols = 22 if include_seasonal_meta else 19
    if n == 0:
        return np.zeros((0, n_cols), dtype=np.float32)

    valid_all = exists_mask.copy()
    for idx, _, _ in u.history:
        valid_all[idx] = False
    warm_v = valid_all & (~is_new_item) & (item_train_counts > 0)
    new_v = valid_all & is_new_item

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

    e_raw = np.where(is_new > 0.5, edlae_br_sc[cands], edlae_warm_sc[cands]).astype(np.float32)
    m_raw = np.where(is_new > 0.5, mvae_br_sc[cands], mvae_warm_sc[cands]).astype(np.float32)
    a_raw = np.where(is_new > 0.5, als_br_sc[cands], als_warm_sc[cands]).astype(np.float32)

    def rrf(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(-arr, kind="mergesort")
        r = np.empty(n, dtype=np.float32)
        r[order] = np.arange(1, n + 1, dtype=np.float32)
        return 1.0 / (15.0 + r)

    e_rr, m_rr, a_rr, c_rr = rrf(e_u), rrf(m_u), rrf(a_u), rrf(c_u)
    cf_mean = (e_u + m_u + a_u) / 3.0
    cf_std = np.sqrt(((e_u - cf_mean) ** 2 + (m_u - cf_mean) ** 2 + (a_u - cf_mean) ** 2) / 3.0)

    vecs = catalog.vectors[cands]
    sem_global = (vecs @ c23_prof.user_vector).astype(np.float32) if not c23_prof.cold_start else np.zeros(n, dtype=np.float32)
    sem_recent = ((vecs @ c23_prof.short_term) * c23_prof.recent_strength).astype(np.float32) if float(np.linalg.norm(c23_prof.short_term)) > 0.5 else np.zeros(n, dtype=np.float32)
    neg_idx = build_negative_vector(catalog.n_items, u.history)
    neg_sim = (vecs @ catalog.vectors[neg_idx].T).max(axis=1).astype(np.float32) if len(neg_idx) > 0 else np.zeros(n, dtype=np.float32)

    log_h = np.full(n, math.log1p(len(u.history)), dtype=np.float32)
    u_mean_pop = float(np.mean([tcut_log_pop[i] for i, _, _ in u.history])) if u.history else 5.0
    pop_diff = (tcut_log_pop[cands] - u_mean_pop).astype(np.float32)
    q_val = tcut_bayes_q[cands]
    cg_flag = np.array([1.0 if is_cross_genre_item(catalog, int(i), u.dominant_tags) else 0.0 for i in cands], dtype=np.float32)

    cols = [
        e_u, m_u, a_u, c_u,
        e_raw, m_raw, a_raw,
        e_rr, m_rr, a_rr, c_rr,
        cf_mean, cf_std,
        sem_global, sem_recent, neg_sim,
        q_val, cg_flag, log_h,
    ]
    if include_seasonal_meta:
        cols.extend([
            air_age_years[cands],
            np.log1p(item_train_counts[cands].astype(np.float32)),
            pop_diff,
        ])
    return np.column_stack(cols).astype(np.float32)


def main() -> None:
    P2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Phase 2 Step 2c: Bulletproof Fair-Universe (air_date <= {TEST_END_STR}) Ablation (device={device}) ===")

    catalog = Catalog.load()
    train_b = sp.load_npz(P2_DATASET_DIR / "train_ui_binary.npz").tocsr()
    train_d3 = sp.load_npz(P2_DATASET_DIR / "train_ui_decay3y.npz").tocsr()
    train_neg = sp.load_npz(P2_DATASET_DIR / "train_ui_neg.npz").tocsr()
    meta_npz = np.load(P2_DATASET_DIR / "tcut_metadata.npz")
    is_new_item_all = meta_npz["is_new_item"].astype(bool)
    tcut_bayes_q = meta_npz["tcut_bayes_quality"].astype(np.float32)
    tcut_votes = meta_npz["tcut_votes"].astype(np.int32)
    hist_votes_2023 = meta_npz["hist_votes_2023"].astype(np.int32)
    tcut_log_pop = np.log1p(np.maximum(0, tcut_votes)).astype(np.float32)

    # STRICT FAIR UNIVERSE: ONLY anime that actually existed by 2023-05-07!
    exists_mask = np.array(
        [(not s.nsfw) and ((not s.date) or (s.date <= TEST_END_STR)) for s in catalog.subjects],
        dtype=bool,
    )
    is_new_item = is_new_item_all & exists_mask
    air_age_years = np.array([parse_air_age_years(s.date, TEST_END_TS) for s in catalog.subjects], dtype=np.float32)

    item_counts = np.diff(train_b.tocsc().indptr).astype(np.int32)
    total_nnz = int(train_b.nnz)
    tail_p80 = int(np.percentile(item_counts[item_counts > 0], 80))
    is_niche_item = exists_mask & (~is_new_item) & (item_counts > 0) & (item_counts <= tail_p80) & (hist_votes_2023 < 2000)

    print(f"  Fair universe (<= {TEST_END_STR}): {int(exists_mask.sum()):,} items "
          f"(removed {int((catalog.non_nsfw_mask & ~exists_mask).sum()):,} future 2024-2026 non-existent items)")
    print(f"  Fair untrained new items (2022-07-01..2023-05-07, 0 train edges): {int(is_new_item.sum()):,}")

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
            f"  [FAIR] {name:34s} | H20={ov['hit20']:.4f} R20={ov['recall20']:.4f} N20={ov['ndcg20']:.4f} "
            f"Unseen={un['ndcg20']:.4f} | WarmR={wt['warm_recall20']:.4f} NewH20={ni['new_hit20']:.4f}({ni['mean_new_items_surfaced']:.2f}) "
            f"| NicheR={ov['long_tail_recall20']:.4f} CG={ov['cross_genre_hit20']:.4f} Cov={ov['catalog_coverage20']:.4f} ILD={ov['ild_semantic20']:.4f}"
        )
        return res

    # [1/3] Fit base models on strictly pre-T_cut training data
    print("\n[1/3] Training Base Models (EDLAE Peak p=0.60, ALS++ d=128, Mult-VAE++ d=256) & Fair Baselines...")
    core23 = Core23ProdBudgetEngine(catalog, tcut_bayes_q, tcut_votes)
    val_c23_prof, val_c23_sc = {}, {}
    for u in eval_val:
        p = core23.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        val_c23_prof[u.user_idx] = p
        val_c23_sc[u.user_idx] = core23.score_all_tcut(p, seed=SEED)
    test_c23_prof, test_c23_sc = {}, {}
    c23_fair_recs, c23_prod300_fair_recs = {}, {}
    for u in eval_test:
        p = core23.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        sc = core23.score_all_tcut(p, seed=SEED)
        test_c23_prof[u.user_idx] = p
        test_c23_sc[u.user_idx] = sc
        c23_fair_recs[u.user_idx] = [i for i, _ in core23.recommend(u.history, top_k=20, use_mmr=True, allowed_item_mask=exists_mask, precomputed_scores=sc, profile=p)]
        # Production 300-budget restricted cleanly to existing items
        sc_ex = np.where(exists_mask, sc, -1e9)
        c300 = core23.recall_production_budget(p, u.history, budget=300)
        m300 = np.zeros(catalog.n_items, dtype=bool); m300[c300] = True; m300 &= exists_mask
        c23_prod300_fair_recs[u.user_idx] = [i for i, _ in core23.recommend(u.history, top_k=20, use_mmr=True, allowed_item_mask=m300, precomputed_scores=sc_ex, profile=p)]

    record("Core23_ExactFull_Fair2023", c23_fair_recs)
    record("Core23_ProdBudget300_Fair2023", c23_prod300_fair_recs)

    edlae = EDLAEModel(n_items=catalog.n_items, reg_lambda=120.0, dropout_p=0.60, min_item_interactions=5, device=device).fit(train_d3)
    U_ed_full, V_ed_br, _ = fit_edlae_svd_content_bridge(edlae, catalog.vectors, item_counts, svd_rank=192, reg=30.0)

    def build_u_mat(hists):
        rows, cols, vals = [], [], []
        for ri, h in enumerate(hists):
            idx, w = build_user_vector(catalog.n_items, h)
            for ii, ww in zip(idx, w):
                rows.append(ri); cols.append(int(ii)); vals.append(float(ww))
        return sp.csr_matrix((np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))), shape=(len(hists), catalog.n_items))

    val_ed_warm = edlae.score_batch(val_hists, mode="full", neg_penalty=0.20)
    test_ed_warm = edlae.score_batch(test_hists, mode="full", neg_penalty=0.20)
    val_ed_br = ((build_u_mat(val_hists) @ U_ed_full) @ V_ed_br.T).astype(np.float32)
    test_ed_br = ((build_u_mat(test_hists) @ U_ed_full) @ V_ed_br.T).astype(np.float32)
    del edlae

    ed_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_ed_warm[pos], u.history, top_k=20, allowed_item_mask=exists_mask)] for pos, u in enumerate(eval_test)}
    record("EDLAE_Peak_Fair2023", ed_recs)

    als = ALSPlusModel(n_items=catalog.n_items, factors=128, regularization=0.10, deg_reg_power=0.15, alpha=18.0, log_conf=True, iterations=14, seed=SEED, device=device).fit(train_d3, content_vecs=catalog.vectors)
    val_als_warm, _ = als.score_batch(val_hists, use_content_bridge=False)
    val_als_br, _ = als.score_batch(val_hists, use_content_bridge=True)
    test_als_warm, _ = als.score_batch(test_hists, use_content_bridge=False)
    test_als_br, _ = als.score_batch(test_hists, use_content_bridge=True)
    del als

    mvae = MultVAEPlusModel(n_items=catalog.n_items, hidden_dim=768, latent_dim=256, tau=0.12, epochs=28, use_neg_channel=True, seed=SEED, device=device).fit(train_d3, train_ui_neg=train_neg, content_vecs=catalog.vectors)
    val_mvae_warm, _ = mvae.score_batch(val_hists, use_content_bridge=False)
    val_mvae_br, _ = mvae.score_batch(val_hists, use_content_bridge=True)
    test_mvae_warm, _ = mvae.score_batch(test_hists, use_content_bridge=False)
    test_mvae_br, _ = mvae.score_batch(test_hists, use_content_bridge=True)
    del mvae

    mvae_br_recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(test_mvae_br[pos], u.history, top_k=20, allowed_item_mask=exists_mask)] for pos, u in enumerate(eval_test)}
    record("MultVAE_ContentBridged_Fair2023", mvae_br_recs)

    # [2/3] Stage-1 Fair Recall + GBDT PureSignal vs GBDT SeasonalAware!
    print("\n[2/3] Fair-Universe GBDT Ablation: PureSignal (NO date/count) vs SeasonalAware (age_years)...")

    def build_stage1_fair(u: EvalUser, ew, eb, mw, mb, ab, cs, budget: int) -> np.ndarray:
        valid_all = exists_mask.copy()
        for idx, _, _ in u.history:
            valid_all[idx] = False
        warm_v = valid_all & (~is_new_item) & (item_counts > 0)
        new_v = valid_all & is_new_item

        ch_e = top_k_indices(ew, warm_v, max(120, budget // 2))
        ch_m = top_k_indices(mw, warm_v, max(100, budget // 2))
        ch_a = top_k_indices(ab, valid_all, max(80, budget // 3))
        ch_c = top_k_indices(cs, valid_all, max(80, budget // 3))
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

    budget_sweeps = {}
    saved_scores_b500 = {}
    saved_recs_b500 = {}

    for mode_name, inc_meta in [("GBDT_PureSignal", False), ("GBDT_SeasonalAware", True)]:
        X_tr_l, y_tr_l, sw_tr_l = [], [], []
        for pos, u in enumerate(eval_val):
            cands = build_stage1_fair(u, val_ed_warm[pos], val_ed_br[pos], val_mvae_warm[pos], val_mvae_br[pos], val_als_br[pos], val_c23_sc[u.user_idx], budget=500)
            X_u = extract_fair_features(
                u, cands, catalog, exists_mask, val_ed_warm[pos], val_ed_br[pos], val_mvae_warm[pos], val_mvae_br[pos],
                val_als_warm[pos], val_als_br[pos], val_c23_sc[u.user_idx], val_c23_prof[u.user_idx],
                item_counts, is_new_item, tcut_bayes_q, tcut_log_pop, air_age_years, include_seasonal_meta=inc_meta,
            )
            y_u = np.array([1 if catalog.idx_to_series[i] in u.target_series else 0 for i in cands], dtype=np.int32)
            sw_u = np.where(y_u == 1, 3.0, 1.0).astype(np.float32)
            X_tr_l.append(X_u); y_tr_l.append(y_u); sw_tr_l.append(sw_u)

        clf = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=80, l2_regularization=5.0, random_state=SEED,
        )
        clf.fit(np.vstack(X_tr_l), np.concatenate(y_tr_l), sample_weight=np.concatenate(sw_tr_l))
        print(f"\n  --- {mode_name} (include_seasonal_meta={inc_meta}) ---")

        sweep_m = {}
        for B in (100, 200, 300, 500, 1000):
            cand_r, cand_rn = [], []
            recs_b = {}
            t_inf = time.perf_counter()
            for pos, u in enumerate(eval_test):
                cands = build_stage1_fair(u, test_ed_warm[pos], test_ed_br[pos], test_mvae_warm[pos], test_mvae_br[pos], test_als_br[pos], test_c23_sc[u.user_idx], budget=B)
                c_sks = {catalog.idx_to_series[i] for i in cands}
                cand_r.append(len(c_sks & u.target_series) / len(u.target_series))
                if u.user_idx in test_new_t:
                    nt = test_new_t[u.user_idx]
                    cand_rn.append(len(c_sks & nt) / len(nt))

                feats = extract_fair_features(
                    u, cands, catalog, exists_mask, test_ed_warm[pos], test_ed_br[pos], test_mvae_warm[pos], test_mvae_br[pos],
                    test_als_warm[pos], test_als_br[pos], test_c23_sc[u.user_idx], test_c23_prof[u.user_idx],
                    item_counts, is_new_item, tcut_bayes_q, tcut_log_pop, air_age_years, include_seasonal_meta=inc_meta,
                )
                sc_c = clf.predict_proba(feats)[:, 1].astype(np.float32)
                full_sc = np.full(catalog.n_items, -1e9, dtype=np.float32)
                full_sc[cands] = sc_c
                # CONSISTENT franchise collapse: allowed_item_mask=exists_mask (NOT raw cands which dropped sequels!)
                recs_b[u.user_idx] = [i for i, _ in catalog.collapse_and_filter_scores(full_sc, u.history, top_k=20, allowed_item_mask=exists_mask)]
                if B == 500:
                    saved_scores_b500[(mode_name, u.user_idx)] = full_sc
            inf_ms = (time.perf_counter() - t_inf) * 1000.0 / len(eval_test)
            ev_b = evaluate_p2_full(catalog, eval_test, recs_b, test_new_t, is_new_item, item_counts, total_nnz)
            ov = ev_b["overall"]; ni = ev_b["untrained_new_items"]; wt = ev_b["warm_targets"]
            sweep_m[str(B)] = {
                "budget": B,
                "stage1_recall": round(float(np.mean(cand_r)), 4),
                "stage1_new_recall": round(float(np.mean(cand_rn)), 4),
                "hit20": ov["hit20"], "recall20": ov["recall20"], "ndcg20": ov["ndcg20"],
                "warm_recall20": wt["warm_recall20"], "new_hit20": ni["new_hit20"],
                "niche_recall20": ov["long_tail_recall20"], "cov20": ov["catalog_coverage20"],
                "ms_per_user": round(inf_ms, 2),
            }
            print(
                f"    [{mode_name:18s} B={B:4d}] S1Rec={np.mean(cand_r):.4f}(New={np.mean(cand_rn):.4f}) -> "
                f"H20={ov['hit20']:.4f} R20={ov['recall20']:.4f} N20={ov['ndcg20']:.4f} "
                f"WarmR={wt['warm_recall20']:.4f} NewH20={ni['new_hit20']:.4f}({ni['mean_new_items_surfaced']:.2f}) "
                f"NicheR={ov['long_tail_recall20']:.4f} ({inf_ms:.2f}ms/u)"
            )
            if B == 300:
                record(f"{mode_name}_B300_Fair", recs_b, {"budget": 300, "include_seasonal_meta": inc_meta})
            if B == 500:
                saved_recs_b500[mode_name] = recs_b
                record(f"{mode_name}_B500_Fair", recs_b, {"budget": 500, "include_seasonal_meta": inc_meta})
        budget_sweeps[mode_name] = sweep_m

    # [3/3] Consistent DCG-Aware Pareto Reranking on BOTH PureSignal & SeasonalAware (using exists_mask consistently!)
    print("\n[3/3] Consistent DCG-Aware Pareto Reranking (PureSignal & SeasonalAware)...")
    pareto_pure_recs, pareto_seas_recs = {}, {}
    for mode_name, target_dict in [("GBDT_PureSignal", pareto_pure_recs), ("GBDT_SeasonalAware", pareto_seas_recs)]:
        for label_suf, pcfg in [
            ("Pareto_New2_Niche3_MMR92", dict(k_new_quota=2, k_niche_quota=3, mmr_lambda=0.92)),
            ("Pareto_New3_Niche4_MMR88", dict(k_new_quota=3, k_niche_quota=4, mmr_lambda=0.88)),
        ]:
            precs = {}
            for u in eval_test:
                full_sc = saved_scores_b500[(mode_name, u.user_idx)]
                precs[u.user_idx] = dcg_aware_pareto_rerank(
                    catalog, core23, test_c23_prof[u.user_idx], u.history, full_sc,
                    is_new_item, is_niche_item, top_k=20, allowed_indices=np.flatnonzero(exists_mask), **pcfg,
                )
            record(f"{mode_name}_{label_suf}", precs, {"budget": 500, **pcfg})
            if label_suf == "Pareto_New2_Niche3_MMR92":
                target_dict.update(precs)

    # Refresh qualitative_cases_p2.md with fair-universe models!
    sample_u = [u for u in eval_test if u.is_unseen and u.user_idx in test_new_t and len(u.tail_target_series) >= 1][:5]
    md = [
        "# Recommendation Core 3.0 第二阶段真实推荐样例（全局时间切分无泄漏 + 公平 2023-05 目录边界 + 真新作盲测）",
        "",
        "全局时间切分：`T_cut = 2022-07-01 UTC`，测试窗 `2022-07-01 ~ 2023-05-07`；所有模型统一限定在 `air_date <= 2023-05-07` 的真实存在目录内，且 `2022-07-01` 后首播动画训练交互数严格为 0；样例均为 `Unseen Fold-In` 真实用户。",
        "- `[HIT]`：命中用户 `2022-07 ~ 2023-05` 真实未来观看系列",
        "- `[真新作]`：`2022-07-01 ~ 2023-05-07` 首播、训练期零交互动画",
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
        md.append("| 排名 | Core 2.3 (Prod 300) | EDLAE Peak (纯协同) | Core 3.0 GBDT 纯信号+Pareto | Core 3.0 GBDT 时令感知+Pareto |")
        md.append("|---:|---|---|---|---|")
        cols = [
            c23_prod300_fair_recs[u.user_idx][:10],
            ed_recs[u.user_idx][:10],
            pareto_pure_recs[u.user_idx][:10],
            pareto_seas_recs[u.user_idx][:10],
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
        "fair_catalog_cutoff": TEST_END_STR,
        "fair_catalog_items": int(exists_mask.sum()),
        "fair_untrained_new_items": int(is_new_item.sum()),
        "budget_sweeps": budget_sweeps,
        "models": results,
    }
    (P2_RESULTS_DIR / "fair_universe_ablation.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPhase 2 Step 2c COMPLETE! Saved to {P2_RESULTS_DIR / 'fair_universe_ablation.json'}")


if __name__ == "__main__":
    main()
