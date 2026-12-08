"""Step 3: Data Scale, Sampling Strategy, and Time-Window / Freshness Impact Study.

Directly informs Fanji's self-maintained Recommendation Core 3.0 dataset design by quantifying:
  1. Scale curve: 2k (AnimePick scale) / 5k / 10k / 20k (bgmlikes scale) / 50k / 114k (100%) users
     -> Accuracy, Long-Tail Recall, Catalog Coverage, Active Item Coverage (>=10 interactions)
  2. Sampling strategy at fixed 20k-user budget:
     - Random users vs Stratified Active-Recent users vs Popular-Page-Biased users
  3. Time-window & Staleness / Drift impact:
     - Full 2008-2023 vs Recent 5y (2018+) vs Recent 3y (2020+) vs Recent 2y (2021+) vs Recent 1y (2022+)
     - Stale 2008-2019 ONLY (simulating 3.5-year staleness, matching bangumi15m in 2026!)
     - Full 2008-2023 + Time Decay (half-life = 3 years)
     Evaluated separately on Recent Targets (aired >= 2020) vs Classic Targets (aired < 2020)!
  4. Preference Signal Weighting Ablation:
     - Binary vs Graded (Status+Rating) vs Super-Like Boost (9-10 emphasis, inspired by AnimePick) vs Explicit-Only

Evaluates strictly on the 2,000 UNSEEN fold-in test users so all subsets have zero user overlap with test!
Saves results to research/recommendation-core-v3/results/scale_and_time_study.json
"""
from __future__ import annotations

import json
import pickle
import time
from datetime import datetime, timezone
from typing import Dict, List, Set

import numpy as np
import scipy.sparse as sp
import torch

from .catalog import Catalog
from .config import DATASET_DIR, RESULTS_DIR, SEED
from .evaluator import EvalUser, evaluate_predictions
from .models.als_model import ImplicitALSModel
from .models.cf_neighborhood import EASERModel


def _ts_of(year: int, month: int = 1, day: int = 1) -> int:
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp())


def eval_with_era_breakdown(
    catalog: Catalog,
    users: List[EvalUser],
    recs: Dict[int, List[int]],
    item_counts: np.ndarray,
    total_nnz: int,
) -> dict:
    base = evaluate_predictions(catalog, users, recs, item_counts, total_nnz)["overall"]

    # Split target recall by target air year: Recent (>=2020) vs Classic (<2020)
    rec_recent_sum = 0.0
    n_recent_u = 0
    rec_classic_sum = 0.0
    n_classic_u = 0
    for u in users:
        r_set = {catalog.idx_to_series[i] for i in recs.get(u.user_idx, [])[:20]}
        recent_t = set()
        classic_t = set()
        for sk in u.target_series:
            e_idx = catalog.series_to_entry_idx.get(sk, -1)
            if e_idx < 0:
                continue
            d = catalog.subjects[e_idx].date
            if d >= "2020-01-01":
                recent_t.add(sk)
            elif d:
                classic_t.add(sk)
        if recent_t:
            n_recent_u += 1
            rec_recent_sum += len(r_set & recent_t) / len(recent_t)
        if classic_t:
            n_classic_u += 1
            rec_classic_sum += len(r_set & classic_t) / len(classic_t)

    base["recent_2020plus_recall20"] = round(rec_recent_sum / max(1, n_recent_u), 6)
    base["classic_pre2020_recall20"] = round(rec_classic_sum / max(1, n_classic_u), 6)
    return base


def build_csr(u: np.ndarray, i: np.ndarray, w: np.ndarray, n_items: int) -> sp.csr_matrix:
    # Re-index active users densely
    uniq_u, inv_u = np.unique(u, return_inverse=True)
    return sp.csr_matrix((w.astype(np.float32), (inv_u.astype(np.int32), i.astype(np.int32))), shape=(len(uniq_u), n_items), dtype=np.float32)


def run_models_on_matrix(
    name: str,
    mat: sp.csr_matrix,
    catalog: Catalog,
    unseen_users: List[EvalUser],
    full_item_counts: np.ndarray,
    full_total_nnz: int,
    device: str,
) -> dict:
    sub_item_counts = np.diff(mat.tocsc().indptr).astype(np.int32)
    items_ge5 = int((sub_item_counts >= 5).sum())
    items_ge15 = int((sub_item_counts >= 15).sum())

    # Choose appropriate regularization lambda scaled gently with user count for EASE^R
    scale_ratio = mat.shape[0] / 113881.0
    ease_lam = max(100.0, 800.0 * scale_ratio)
    min_cnt = 5 if mat.shape[0] < 15000 else 10

    ease = EASERModel(n_items=catalog.n_items, reg_lambda=ease_lam, min_item_interactions=min_cnt, top_k_prune=0, device=device).fit(mat)
    ease_sc = ease.score_batch([u.history for u in unseen_users], use_pruned=False)
    ease_recs = {u.user_idx: [idx for idx, _ in catalog.collapse_and_filter_scores(ease_sc[pos], u.history, top_k=20)] for pos, u in enumerate(unseen_users)}
    del ease_sc
    ease_res = eval_with_era_breakdown(catalog, unseen_users, ease_recs, full_item_counts, full_total_nnz)
    ease_sec = round(ease.train_time_sec, 2)
    del ease

    als = ImplicitALSModel(n_items=catalog.n_items, factors=128, alpha=15.0, regularization=0.1, iterations=12, seed=SEED, device=device).fit(mat)
    als_recs = {}
    for u in unseen_users:
        sc = als.score_user(u.history, train_user_idx=-1, force_foldin=True)
        als_recs[u.user_idx] = [idx for idx, _ in catalog.collapse_and_filter_scores(sc, u.history, top_k=20)]
    als_res = eval_with_era_breakdown(catalog, unseen_users, als_recs, full_item_counts, full_total_nnz)
    als_sec = round(als.train_time_sec, 2)
    del als

    print(
        f"  [{name:26s}] u={mat.shape[0]:>7,d} nnz={mat.nnz:>10,d} items>=15={items_ge15:>5,d} | "
        f"EASE NDCG={ease_res['ndcg20']:.4f} Rec={ease_res['recall20']:.4f} Tail={ease_res['long_tail_recall20']:.4f} "
        f"Recent={ease_res['recent_2020plus_recall20']:.4f} | "
        f"ALS NDCG={als_res['ndcg20']:.4f} Rec={als_res['recall20']:.4f}"
    )

    return {
        "n_users": int(mat.shape[0]),
        "nnz": int(mat.nnz),
        "items_ge5": items_ge5,
        "items_ge15": items_ge15,
        "ease_train_sec": ease_sec,
        "als_train_sec": als_sec,
        "ease": ease_res,
        "als": als_res,
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Step 3: Data Scale, Sampling & Time-Window Study (device={device}) ===")
    catalog = Catalog.load()
    edges = np.load(DATASET_DIR / "train_cf_edges.npz")
    u_all = edges["u"]
    i_all = edges["i"]
    w_all = edges["w"]
    ts_all = edges["ts"]

    train_ui_b = sp.load_npz(DATASET_DIR / "train_ui_binary.npz").tocsr()
    full_item_counts = np.diff(train_ui_b.tocsc().indptr).astype(np.int32)
    full_total_nnz = int(train_ui_b.nnz)
    n_train_users = train_ui_b.shape[0]

    with (DATASET_DIR / "eval_test.pkl").open("rb") as f:
        eval_test: List[EvalUser] = pickle.load(f)
    unseen_users = [u for u in eval_test if u.is_unseen]
    print(f"  Evaluating on {len(unseen_users):,} strictly UNSEEN fold-in test users")

    rng = np.random.default_rng(SEED)
    all_user_ids = np.arange(n_train_users, dtype=np.int32)
    user_nnz = np.diff(train_ui_b.indptr)
    # Latest activity timestamp per training user
    user_max_ts = np.zeros(n_train_users, dtype=np.int64)
    np.maximum.at(user_max_ts, u_all, ts_all)

    # ------------------------------------------------------------------
    # Part A: Dataset Scale Curve (Random Users: 2k, 5k, 10k, 20k, 50k, 100%)
    # ------------------------------------------------------------------
    print("\n--- Part A: User Scale Curve (Random Sampling) ---")
    scale_results = {}
    perm_all = rng.permutation(all_user_ids)
    for n_u in (2000, 5000, 10000, 20000, 50000, n_train_users):
        label = f"random_{n_u//1000}k" if n_u < n_train_users else "full_114k"
        chosen_u = np.zeros(n_train_users, dtype=bool)
        chosen_u[perm_all[:n_u]] = True
        mask = chosen_u[u_all]
        mat = build_csr(u_all[mask], i_all[mask], w_all[mask], catalog.n_items)
        scale_results[label] = run_models_on_matrix(label, mat, catalog, unseen_users, full_item_counts, full_total_nnz, device)

    # ------------------------------------------------------------------
    # Part B: Sampling Strategy at Fixed 20,000-User Budget
    # ------------------------------------------------------------------
    print("\n--- Part B: Sampling Strategy at Fixed 20,000-User Budget ---")
    sampling_results = {}
    sampling_results["random_20k"] = scale_results["random_20k"]

    # B1. Stratified Active & Recent Users (users active since 2021 with >=20 interactions — ideal Fanji crawler target!)
    active_recent = np.flatnonzero((user_nnz >= 20) & (user_max_ts >= _ts_of(2021, 1, 1)))
    pick_ar = rng.choice(active_recent, size=min(20000, len(active_recent)), replace=False)
    chosen_u = np.zeros(n_train_users, dtype=bool)
    chosen_u[pick_ar] = True
    mask = chosen_u[u_all]
    mat = build_csr(u_all[mask], i_all[mask], w_all[mask], catalog.n_items)
    sampling_results["active_recent_20k"] = run_models_on_matrix("active_recent_20k", mat, catalog, unseen_users, full_item_counts, full_total_nnz, device)

    # B2. Popular-Anime-Enumerated Users (simulating AnimePick's top-200 popular anime page enumeration!)
    top200_items = np.argsort(-full_item_counts)[:200]
    in_top200 = np.zeros(catalog.n_items, dtype=bool)
    in_top200[top200_items] = True
    user_pop_hits = np.bincount(u_all[in_top200[i_all]], minlength=n_train_users)
    # Sample proportional to popular hits (just like enumerating users from popular anime pages)
    probs = user_pop_hits.astype(np.float64)
    probs = probs / probs.sum()
    pick_pop = rng.choice(all_user_ids, size=20000, replace=False, p=probs)
    chosen_u = np.zeros(n_train_users, dtype=bool)
    chosen_u[pick_pop] = True
    mask = chosen_u[u_all]
    mat = build_csr(u_all[mask], i_all[mask], w_all[mask], catalog.n_items)
    sampling_results["popular_biased_20k"] = run_models_on_matrix("popular_biased_20k", mat, catalog, unseen_users, full_item_counts, full_total_nnz, device)

    # B3. Compact Active-Recent 5,000 users (low-cost weekly crawler feasibility check!)
    pick_ar5 = rng.choice(active_recent, size=min(5000, len(active_recent)), replace=False)
    chosen_u = np.zeros(n_train_users, dtype=bool)
    chosen_u[pick_ar5] = True
    mask = chosen_u[u_all]
    mat = build_csr(u_all[mask], i_all[mask], w_all[mask], catalog.n_items)
    sampling_results["active_recent_5k"] = run_models_on_matrix("active_recent_5k", mat, catalog, unseen_users, full_item_counts, full_total_nnz, device)

    # ------------------------------------------------------------------
    # Part C: Time-Window, Staleness (Drift), and Time-Decay Study
    # ------------------------------------------------------------------
    print("\n--- Part C: Time-Window, Staleness & Time-Decay Study ---")
    time_results = {}
    time_results["full_2008_2023"] = scale_results["full_114k"]

    windows = [
        ("recent_5y_2018_2023", _ts_of(2018, 1, 1), None),
        ("recent_3y_2020_2023", _ts_of(2020, 1, 1), None),
        ("recent_2y_2021_2023", _ts_of(2021, 1, 1), None),
        ("recent_1y_2022_2023", _ts_of(2022, 1, 1), None),
        ("stale_2008_2019_only", None, _ts_of(2020, 1, 1)),  # simulates 3.5-year staleness!
    ]
    for wname, t_min, t_max in windows:
        mask = np.ones(len(ts_all), dtype=bool)
        if t_min is not None:
            mask &= ts_all >= t_min
        if t_max is not None:
            mask &= ts_all < t_max
        mat = build_csr(u_all[mask], i_all[mask], w_all[mask], catalog.n_items)
        time_results[wname] = run_models_on_matrix(wname, mat, catalog, unseen_users, full_item_counts, full_total_nnz, device)

    # Exponential time-decay weighting (half-life = 3 years from max_ts = 2023-05-07)
    max_ts = float(ts_all.max())
    age_years = np.maximum(0.0, (max_ts - ts_all.astype(np.float64)) / (365.25 * 86400.0))
    decay_w = w_all * np.power(0.5, age_years / 3.0).astype(np.float32)
    mat_decay = build_csr(u_all, i_all, decay_w, catalog.n_items)
    time_results["full_time_decay_hl3y"] = run_models_on_matrix("full_time_decay_hl3y", mat_decay, catalog, unseen_users, full_item_counts, full_total_nnz, device)

    # ------------------------------------------------------------------
    # Part D: Preference Signal Ablation (Binary vs Graded vs Explicit-Only)
    # ------------------------------------------------------------------
    print("\n--- Part D: Preference Signal Ablation ---")
    signal_results = {}
    signal_results["graded_status_rating"] = scale_results["full_114k"]

    mat_bin = build_csr(u_all, i_all, np.ones_like(w_all), catalog.n_items)
    signal_results["binary_implicit"] = run_models_on_matrix("binary_implicit", mat_bin, catalog, unseen_users, full_item_counts, full_total_nnz, device)

    # Super-like boost (AnimePick insight: amplify 9-10 ratings where w >= 1.25)
    super_w = np.where(w_all >= 1.24, w_all * 1.6, w_all).astype(np.float32)
    mat_super = build_csr(u_all, i_all, super_w, catalog.n_items)
    signal_results["superlike_9_10_boost"] = run_models_on_matrix("superlike_9_10_boost", mat_super, catalog, unseen_users, full_item_counts, full_total_nnz, device)

    # Explicit rated only (>=7 stars, ignoring unrated collections — like bgmlikes v1)
    exp = np.load(DATASET_DIR / "explicit_ratings.npz")
    m_pos_exp = exp["r"] >= 7.0
    mat_exp = build_csr(exp["u"][m_pos_exp], exp["i"][m_pos_exp], (exp["r"][m_pos_exp] - 5.0) / 5.0, catalog.n_items)
    signal_results["explicit_rated_only_ge7"] = run_models_on_matrix("explicit_rated_only_ge7", mat_exp, catalog, unseen_users, full_item_counts, full_total_nnz, device)

    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_protocol": "2,000 strictly unseen fold-in test users, temporal whole-series holdout",
        "scale_curve": scale_results,
        "sampling_strategy_20k": sampling_results,
        "time_window_and_drift": time_results,
        "signal_weighting": signal_results,
    }
    out_path = RESULTS_DIR / "scale_and_time_study.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nScale & time-window study complete! Saved to {out_path}")


if __name__ == "__main__":
    main()
