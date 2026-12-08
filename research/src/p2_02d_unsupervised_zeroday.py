"""Phase 2 Step 2d: Strict Zero-Day (0 Labels in Test Window) Unsupervised Core 3.0 Hybrid Benchmark.

Explicitly separates:
  - Strict Day-0 Cold-Start (ZERO supervised training labels from 2022-07..2023-05! Purely pre-T_cut models
    + fixed/unsupervised combination + controlled Pareto slots)
  - Early-Feedback Supervised GBDT (from Step 2c, trained on 1,000 early-window users)

Evaluates on the exact same Fair Universe (air_date <= 2023-05-07, 935 untrained new items) & 5,000 test users.
Saves to research/recommendation-core-v3/results/phase2/unsupervised_zeroday_eval.json.
"""
from __future__ import annotations

import json
import pickle
import time
from typing import Dict, List, Set

import numpy as np
import scipy.sparse as sp
import torch

from .catalog import Catalog
from .config import RESULTS_DIR, SEED, WORK_DIR
from .evaluator import EvalUser
from .models.cf_neighborhood import build_user_vector
from .p2_02_deep_experiments import evaluate_p2_full, multi_channel_recall_union, top_k_indices, top_tail_norm_row
from .p2_02b_ranker_and_tuning import dcg_aware_pareto_rerank, fit_edlae_svd_content_bridge
from .p2_models_advanced import ALSPlusModel, Core23ProdBudgetEngine, EDLAEModel, MultVAEPlusModel

P2_DATASET_DIR = WORK_DIR / "dataset_p2_temporal"
P2_RESULTS_DIR = RESULTS_DIR / "phase2"
TEST_END_STR = "2023-05-07"


def main() -> None:
    P2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Phase 2 Step 2d: Strict Day-0 Zero-Label Hybrid Benchmark (air_date <= {TEST_END_STR}, device={device}) ===")

    catalog = Catalog.load()
    train_b = sp.load_npz(P2_DATASET_DIR / "train_ui_binary.npz").tocsr()
    train_d3 = sp.load_npz(P2_DATASET_DIR / "train_ui_decay3y.npz").tocsr()
    train_neg = sp.load_npz(P2_DATASET_DIR / "train_ui_neg.npz").tocsr()
    meta_npz = np.load(P2_DATASET_DIR / "tcut_metadata.npz")
    is_new_all = meta_npz["is_new_item"].astype(bool)
    tcut_bayes_q = meta_npz["tcut_bayes_quality"].astype(np.float32)
    tcut_votes = meta_npz["tcut_votes"].astype(np.int32)
    hist_votes_2023 = meta_npz["hist_votes_2023"].astype(np.int32)

    exists_mask = np.array([(not s.nsfw) and ((not s.date) or (s.date <= TEST_END_STR)) for s in catalog.subjects], dtype=bool)
    is_new_item = is_new_all & exists_mask
    item_counts = np.diff(train_b.tocsc().indptr).astype(np.int32)
    total_nnz = int(train_b.nnz)
    tail_p80 = int(np.percentile(item_counts[item_counts > 0], 80))
    is_niche_item = exists_mask & (~is_new_item) & (item_counts > 0) & (item_counts <= tail_p80) & (hist_votes_2023 < 2000)

    with (P2_DATASET_DIR / "eval_test.pkl").open("rb") as f:
        test_pkg = pickle.load(f)
    eval_test: List[EvalUser] = test_pkg["users"]
    test_new_t: Dict[int, Set[str]] = test_pkg["new_item_targets"]
    test_hists = [u.history for u in eval_test]

    # Train base pre-T_cut models ONLY (0 labels from test window!)
    edlae = EDLAEModel(n_items=catalog.n_items, reg_lambda=120.0, dropout_p=0.60, min_item_interactions=5, device=device).fit(train_d3)
    U_ed_full, V_ed_br, _ = fit_edlae_svd_content_bridge(edlae, catalog.vectors, item_counts, svd_rank=192, reg=30.0)
    sc_e_warm = edlae.score_batch(test_hists, mode="full", neg_penalty=0.20)
    rows, cols, vals = [], [], []
    for ri, h in enumerate(test_hists):
        idx, w = build_user_vector(catalog.n_items, h)
        for ii, ww in zip(idx, w):
            rows.append(ri); cols.append(int(ii)); vals.append(float(ww))
    u_mat = sp.csr_matrix((np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))), shape=(len(test_hists), catalog.n_items))
    sc_e_br = ((u_mat @ U_ed_full) @ V_ed_br.T).astype(np.float32)
    del edlae

    als = ALSPlusModel(n_items=catalog.n_items, factors=128, regularization=0.10, deg_reg_power=0.15, alpha=18.0, log_conf=True, iterations=14, seed=SEED, device=device).fit(train_d3, content_vecs=catalog.vectors)
    sc_a_warm, _ = als.score_batch(test_hists, use_content_bridge=False)
    sc_a_br, _ = als.score_batch(test_hists, use_content_bridge=True)
    del als

    mvae = MultVAEPlusModel(n_items=catalog.n_items, hidden_dim=768, latent_dim=256, tau=0.12, epochs=28, use_neg_channel=True, seed=SEED, device=device).fit(train_d3, train_ui_neg=train_neg, content_vecs=catalog.vectors)
    sc_m_warm, _ = mvae.score_batch(test_hists, use_content_bridge=False)
    sc_m_br, _ = mvae.score_batch(test_hists, use_content_bridge=True)
    del mvae

    core23 = Core23ProdBudgetEngine(catalog, tcut_bayes_q, tcut_votes)
    c23_prof, c23_sc = {}, {}
    for u in eval_test:
        p = core23.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        c23_prof[u.user_idx] = p
        c23_sc[u.user_idx] = core23.score_all_tcut(p, seed=SEED)

    # Compute Unsupervised Day-0 Hybrid Score (ZERO Val/Test labels!)
    # Warm items: adaptive user-activity fusion of EDLAE + MultVAE++ + ALS++ + Core 2.3
    # Untrained New items (0 train edges): Zero-Shot Content-Bridged Collaborative fusion (MultVAE_Br + EDLAE_Br + ALS_Br + Core23)
    day0_scores = {}
    for pos, u in enumerate(eval_test):
        valid = exists_mask.copy()
        for idx, _, _ in u.history:
            valid[idx] = False
        warm_v = valid & (~is_new_item) & (item_counts > 0)
        new_v = valid & is_new_item

        e_w = top_tail_norm_row(sc_e_warm[pos], warm_v)
        m_w = top_tail_norm_row(sc_m_warm[pos], warm_v)
        a_w = top_tail_norm_row(sc_a_warm[pos], warm_v)
        c_a = top_tail_norm_row(c23_sc[u.user_idx], valid)

        # Adaptive content weight by user history length (cold users rely more on Core 2.3 semantics)
        w_c = 0.22 if len(u.history) <= 14 else (0.14 if len(u.history) <= 49 else 0.08)
        warm_sc = (1.0 - w_c) * (0.50 * e_w + 0.34 * m_w + 0.16 * a_w) + w_c * c_a

        # Zero-shot Day-0 collaborative bridge score for untrained new items
        m_n = top_tail_norm_row(sc_m_br[pos], new_v)
        e_n = top_tail_norm_row(sc_e_br[pos], new_v)
        a_n = top_tail_norm_row(sc_a_br[pos], new_v)
        c_n = top_tail_norm_row(c23_sc[u.user_idx], new_v)
        new_sc = 0.42 * m_n + 0.26 * e_n + 0.14 * a_n + 0.18 * c_n

        # Combine cleanly (new items gently scaled at 0.82 so they compete on merit without flooding warm hits)
        blended = np.where(is_new_item, 0.82 * new_sc, warm_sc).astype(np.float32)
        day0_scores[u.user_idx] = blended

    results = {}

    def record(name: str, recs: Dict[int, List[int]], extra: dict = None):
        res = evaluate_p2_full(catalog, eval_test, recs, test_new_t, is_new_item, item_counts, total_nnz)
        res["meta"] = extra or {}
        results[name] = res
        ov = res["overall"]; un = res["by_split"]["unseen_foldin"]; ni = res["untrained_new_items"]; wt = res["warm_targets"]
        print(
            f"  [DAY0] {name:36s} | H20={ov['hit20']:.4f} R20={ov['recall20']:.4f} N20={ov['ndcg20']:.4f} "
            f"Unseen={un['ndcg20']:.4f} | WarmR={wt['warm_recall20']:.4f} NewH20={ni['new_hit20']:.4f}({ni['mean_new_items_surfaced']:.2f}) "
            f"| NicheR={ov['long_tail_recall20']:.4f} CG={ov['cross_genre_hit20']:.4f} Cov={ov['catalog_coverage20']:.4f} ILD={ov['ild_semantic20']:.4f}"
        )

    # Full-catalog Day-0 Hybrid + Budgeted (B=300, B=500) + Controlled Pareto Slots!
    recs_full = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(day0_scores[u.user_idx], u.history, top_k=20, allowed_item_mask=exists_mask)] for u in eval_test}
    record("Day0_UnsupHybrid_Full", recs_full, {"zero_test_window_labels": True})

    # Bounded recall budget B=300 & B=500 on Day-0 Unsupervised Hybrid
    for B in (300, 500):
        recs_b = {}
        for pos, u in enumerate(eval_test):
            valid = exists_mask.copy()
            for idx, _, _ in u.history:
                valid[idx] = False
            warm_v = valid & (~is_new_item) & (item_counts > 0)
            new_v = valid & is_new_item
            ch_e = top_k_indices(sc_e_warm[pos], warm_v, max(120, B // 2))
            ch_m = top_k_indices(sc_m_warm[pos], warm_v, max(100, B // 2))
            ch_a = top_k_indices(sc_a_br[pos], valid, max(80, B // 3))
            ch_c = top_k_indices(c23_sc[u.user_idx], valid, max(80, B // 3))
            ch_new = top_k_indices(day0_scores[u.user_idx], new_v, max(45, B // 5))
            cands = multi_channel_recall_union(
                [(ch_e, int(B * 0.38)), (ch_m, int(B * 0.28)), (ch_a, int(B * 0.20)), (ch_c, int(B * 0.16)), (ch_new, int(B * 0.18))],
                budget=B,
            )
            sc_b = np.full(catalog.n_items, -1e9, dtype=np.float32)
            sc_b[cands] = day0_scores[u.user_idx][cands]
            recs_b[u.user_idx] = [i for i, _ in catalog.collapse_and_filter_scores(sc_b, u.history, top_k=20, allowed_item_mask=exists_mask)]
        record(f"Day0_UnsupHybrid_Budget{B}", recs_b, {"budget": B, "zero_test_window_labels": True})

    # Controlled Pareto Quota on Day-0 Unsupervised Hybrid (strictly 0 labels!)
    ex_idx = np.flatnonzero(exists_mask)
    for label, pcfg in [
        ("Day0_Pareto_New2", dict(k_new_quota=2, k_niche_quota=0, mmr_lambda=1.0)),
        ("Day0_Pareto_New2_Niche3_MMR92", dict(k_new_quota=2, k_niche_quota=3, mmr_lambda=0.92)),
        ("Day0_Pareto_New4_Niche3_MMR92", dict(k_new_quota=4, k_niche_quota=3, mmr_lambda=0.92)),
    ]:
        precs = {
            u.user_idx: dcg_aware_pareto_rerank(
                catalog, core23, c23_prof[u.user_idx], u.history, day0_scores[u.user_idx],
                is_new_item, is_niche_item, top_k=20, allowed_indices=ex_idx, **pcfg,
            )
            for u in eval_test
        }
        record(label, precs, {"zero_test_window_labels": True, **pcfg})

    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fair_catalog_cutoff": TEST_END_STR,
        "zero_test_window_labels": True,
        "models": results,
    }
    (P2_RESULTS_DIR / "unsupervised_zeroday_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPhase 2 Step 2d COMPLETE! Saved to {P2_RESULTS_DIR / 'unsupervised_zeroday_eval.json'}")


if __name__ == "__main__":
    main()
