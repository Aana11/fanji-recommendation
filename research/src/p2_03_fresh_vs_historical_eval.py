"""Phase 2 Step 3: Historical (Bangumi15M 2023) vs Self-Maintained Fresh (2023-2026) vs Mixed Dataset Evaluation.

Evaluates on a STRICT Zero-Leakage Modern Global Temporal Cutoff Benchmark derived from the
newly collected self-maintained Bangumi v0 API dataset (target ~20,000 valid users).

Regimes compared on the EXACT same future test users (stratified by user activity cohort,
including both in-train and unseen fold-in users):
  0. Core 2.3 Content-Only Baseline (EmbeddingGemma 256D)
  1. Historical Only (Bangumi15M, 2008..2023-05)
  2. Fresh Only (Self-maintained v0 API dataset, unweighted)
  3. Fresh Only + Time Decay (half-life = 3.0y)
  4. Mixed Unweighted (Bangumi15M + Fresh)
  5. Mixed + Time Decay (half-life = 3.0y)
  6. Mixed + Time Decay (half-life = 2.0y)

Also runs a Fresh User-Scale Curve (2k / 5k / 10k / Full Fresh) and exports:
  - research/recommendation-core-v3/results/phase2/fresh_dataset_audit.json
  - research/recommendation-core-v3/results/phase2/fresh_vs_historical_eval.json
  - research/recommendation-core-v3/results/phase2/qualitative_cases_2026.md
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from .catalog import Catalog
from .config import (
    BANGUMI15M_DIR,
    RESULTS_DIR,
    SEED,
    STATUS_COLLECT,
    STATUS_DOING,
    STATUS_DROPPED,
    STATUS_ON_HOLD,
    STATUS_WISH,
    WORK_DIR,
)
from .evaluator import EvalUser, evaluate_predictions, user_dominant_tags
from .models.cf_neighborhood import build_user_vector
from .p2_02_deep_experiments import evaluate_p2_full, top_tail_norm_row
from .p2_02b_ranker_and_tuning import dcg_aware_pareto_rerank, fit_edlae_svd_content_bridge
from .p2_collector_v0 import SHARDS_DIR, STATE_DB
from .p2_models_advanced import ALSPlusModel, Core23ProdBudgetEngine, EDLAEModel, MultVAEPlusModel
from .pipeline_v3 import compute_preference_weights

P2_RESULTS_DIR = RESULTS_DIR / "phase2"

STATUS_STR_TO_INT = {
    "wish": STATUS_WISH,
    "collect": STATUS_COLLECT,
    "doing": STATUS_DOING,
    "on_hold": STATUS_ON_HOLD,
    "dropped": STATUS_DROPPED,
}

POST_B15M_DATE = "2023-05-08"


def load_fresh_shards(catalog: Catalog) -> Tuple[pd.DataFrame, dict]:
    """Load, deduplicate, align, and audit all self-maintained v0 API Parquet shards."""
    shards = sorted(SHARDS_DIR.glob("shard_*.parquet"))
    if not shards:
        raise RuntimeError(f"No Parquet shards found in {SHARDS_DIR}")
    frames = [pd.read_parquet(p) for p in shards]
    df = pd.concat(frames, ignore_index=True)
    raw_rows = len(df)

    # Deduplicate keeping latest updated_at per (anon_user_hash, subject_id)
    df = df.sort_values("updated_at", kind="mergesort")
    df = df.drop_duplicates(subset=["anon_user_hash", "subject_id"], keep="last")
    dedup_rows = len(df)

    # Map to Fanji non-NSFW catalog
    max_sid = max(int(df["subject_id"].max()), int(catalog.idx_to_id.max()))
    sid_to_idx = np.full(max_sid + 1, -1, dtype=np.int32)
    for idx, sid in enumerate(catalog.idx_to_id):
        sid_to_idx[int(sid)] = idx

    sids = df["subject_id"].values.astype(np.int64)
    mapped = np.where((sids >= 0) & (sids <= max_sid), sid_to_idx[np.clip(sids, 0, max_sid)], -1)
    valid = mapped >= 0
    valid[valid] &= catalog.non_nsfw_mask[mapped[valid]]

    df = df.loc[valid].copy()
    df["item_idx"] = mapped[valid].astype(np.int32)
    df["status"] = df["status"].astype(np.int8)
    df["rating"] = df["rating"].astype(np.int8)
    df["ts"] = df["updated_at"].astype(np.int64)

    # Filter anomalous timestamps (before 2008-01-01 or far future)
    min_valid_ts = int(datetime(2008, 1, 1, tzinfo=timezone.utc).timestamp())
    now_cap = int(time.time()) + 86400 * 7
    df = df[(df["ts"] >= min_valid_ts) & (df["ts"] <= now_cap)].copy()

    # Audit stats
    n_users = int(df["anon_user_hash"].nunique())
    min_ts = int(df["ts"].min())
    max_ts = int(df["ts"].max())
    years = pd.to_datetime(df["ts"], unit="s", utc=True).dt.year
    year_counts = {str(int(y)): int(c) for y, c in years.value_counts().sort_index().items()}
    status_counts = {str(int(k)): int(v) for k, v in df["status"].value_counts().sort_index().items()}
    rated_ratio = float((df["rating"] > 0).mean())

    # Coverage of post-2023-05-08 anime (compared directly to bangumi15M's 14.30%!)
    item_cnt = np.bincount(df["item_idx"].values, minlength=catalog.n_items)
    post23_all = [s.idx for s in catalog.subjects if (not s.nsfw) and s.date >= POST_B15M_DATE]
    post23_pop100 = [s.idx for s in catalog.subjects if (not s.nsfw) and s.date >= POST_B15M_DATE and s.rating_total >= 100]
    post23_valid_main = [s.idx for s in catalog.subjects if catalog.is_valid_entry[s.idx] and s.date >= POST_B15M_DATE]

    # Year-by-year anime release coverage (items with >=5 interactions)
    air_year_cov = {}
    for yr in ("2022", "2023", "2024", "2025", "2026"):
        pool = [s.idx for s in catalog.subjects if (not s.nsfw) and s.date.startswith(yr) and s.rating_total >= 50]
        if pool:
            cov1 = sum(1 for i in pool if item_cnt[i] >= 1) / len(pool)
            cov5 = sum(1 for i in pool if item_cnt[i] >= 5) / len(pool)
            cov20 = sum(1 for i in pool if item_cnt[i] >= 20) / len(pool)
            air_year_cov[yr] = {
                "catalog_items_ge50votes": len(pool),
                "cov_ge1": round(cov1, 4),
                "cov_ge5": round(cov5, 4),
                "cov_ge20": round(cov20, 4),
            }

    audit = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "shard_count": len(shards),
        "raw_rows": int(raw_rows),
        "dedup_rows": int(dedup_rows),
        "mapped_non_nsfw_rows": int(len(df)),
        "unique_valid_users": n_users,
        "mean_rows_per_user": round(len(df) / max(1, n_users), 2),
        "time_min_utc": datetime.fromtimestamp(min_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "time_max_utc": datetime.fromtimestamp(max_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "interactions_by_year": year_counts,
        "status_distribution": status_counts,
        "explicit_rating_ratio": round(rated_ratio, 4),
        "catalog_items_ge1": int((item_cnt >= 1).sum()),
        "catalog_items_ge5": int((item_cnt >= 5).sum()),
        "catalog_items_ge20": int((item_cnt >= 20).sum()),
        "post2023_05_coverage": {
            "all_non_nsfw_total": len(post23_all),
            "all_non_nsfw_ge1": round(sum(1 for i in post23_all if item_cnt[i] >= 1) / max(1, len(post23_all)), 4),
            "all_non_nsfw_ge5": round(sum(1 for i in post23_all if item_cnt[i] >= 5) / max(1, len(post23_all)), 4),
            "pop_ge100_total": len(post23_pop100),
            "pop_ge100_ge1": round(sum(1 for i in post23_pop100 if item_cnt[i] >= 1) / max(1, len(post23_pop100)), 4),
            "pop_ge100_ge5": round(sum(1 for i in post23_pop100 if item_cnt[i] >= 5) / max(1, len(post23_pop100)), 4),
            "pop_ge100_ge20": round(sum(1 for i in post23_pop100 if item_cnt[i] >= 20) / max(1, len(post23_pop100)), 4),
            "valid_mainline_total": len(post23_valid_main),
            "valid_mainline_ge5": round(sum(1 for i in post23_valid_main if item_cnt[i] >= 5) / max(1, len(post23_valid_main)), 4),
        },
        "air_year_coverage_ge50votes": air_year_cov,
    }
    return df, audit


def load_bangumi15m_full(catalog: Catalog) -> pd.DataFrame:
    """Load full historical Bangumi15M (cutoff 2023-05-07) aligned to Fanji non-NSFW catalog."""
    raw_csv = BANGUMI15M_DIR / "bangumi15M" / "raw_data" / "AnonymousUserCollection.csv"
    df = pd.read_csv(
        raw_csv,
        dtype={
            "user_id": "string",
            "subject_id": "int64",
            "rating": "int16",
            "type": "string",
            "updated_at": "string",
            "subject_type": "int8",
        },
    )
    ts_series = pd.to_datetime(df["updated_at"], errors="coerce", utc=True)
    df["ts"] = ts_series.dt.as_unit("s").astype("int64").values
    df = df.sort_values("ts", kind="mergesort")
    df = df.drop_duplicates(subset=["user_id", "subject_id"], keep="last")
    df["status"] = df["type"].map(STATUS_STR_TO_INT).fillna(0).astype(np.int8)

    max_sid = max(int(df["subject_id"].max()), int(catalog.idx_to_id.max()))
    sid_to_idx = np.full(max_sid + 1, -1, dtype=np.int32)
    for idx, sid in enumerate(catalog.idx_to_id):
        sid_to_idx[int(sid)] = idx
    sids = df["subject_id"].values
    mapped = np.where((sids >= 0) & (sids <= max_sid), sid_to_idx[np.clip(sids, 0, max_sid)], -1)
    valid = mapped >= 0
    valid[valid] &= catalog.non_nsfw_mask[mapped[valid]]

    out = pd.DataFrame({
        "anon_user_hash": "b15m_" + df.loc[valid, "user_id"].astype(str),
        "item_idx": mapped[valid].astype(np.int32),
        "status": df.loc[valid, "status"].values.astype(np.int8),
        "rating": df.loc[valid, "rating"].values.astype(np.int8),
        "ts": df.loc[valid, "ts"].values.astype(np.int64),
    })
    return out


def build_csr_from_df(
    df: pd.DataFrame,
    n_items: int,
    ref_ts: Optional[int] = None,
    half_life_years: Optional[float] = None,
    min_user_pos: int = 2,
) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    """Build positive weighted CSR + negative binary CSR matrices from standardized dataframe."""
    s_arr = df["status"].values.astype(np.int8)
    r_arr = df["rating"].values.astype(np.int8)
    t_arr = df["ts"].values.astype(np.int64)
    i_arr = df["item_idx"].values.astype(np.int32)

    w = compute_preference_weights(s_arr, r_arr, timestamps=None, half_life_years=None)
    if half_life_years is not None and half_life_years > 0 and len(t_arr) > 0:
        t_ref = float(ref_ts) if ref_ts is not None else float(t_arr.max())
        age_y = np.maximum(0.0, (t_ref - t_arr.astype(np.float64)) / (365.25 * 86400.0))
        w = (w * np.power(0.5, age_y / half_life_years)).astype(np.float32)

    pos_m = w > 0
    neg_m = (s_arr == STATUS_DROPPED) | ((r_arr >= 1) & (r_arr <= 4))

    u_codes, _ = pd.factorize(df["anon_user_hash"].values, sort=False)
    n_raw_u = int(u_codes.max()) + 1 if len(u_codes) > 0 else 0
    pos_u_cnt = np.bincount(u_codes[pos_m], minlength=n_raw_u)
    kept_u = np.flatnonzero(pos_u_cnt >= min_user_pos)

    raw_to_tr = np.full(n_raw_u, -1, dtype=np.int32)
    raw_to_tr[kept_u] = np.arange(len(kept_u), dtype=np.int32)
    n_tr_u = len(kept_u)

    pu = raw_to_tr[u_codes[pos_m]]
    vp = pu >= 0
    pos_mat = sp.csr_matrix(
        (w[pos_m][vp], (pu[vp], i_arr[pos_m][vp])),
        shape=(n_tr_u, n_items),
        dtype=np.float32,
    )

    nu = raw_to_tr[u_codes[neg_m]]
    vn = nu >= 0
    neg_mat = sp.csr_matrix(
        (np.ones(int(vn.sum()), dtype=np.float32), (nu[vn], i_arr[neg_m][vn])),
        shape=(n_tr_u, n_items),
        dtype=np.float32,
    )
    return pos_mat, neg_mat


def evaluate_modern_regime(
    regime_name: str,
    pos_mat: sp.csr_matrix,
    neg_mat: sp.csr_matrix,
    catalog: Catalog,
    exists_mask: np.ndarray,
    eval_test: List[EvalUser],
    post23_targets: Dict[int, Set[str]],
    untrained_new_targets: Dict[int, Set[str]],
    is_post23_item: np.ndarray,
    is_untrained_new: np.ndarray,
    is_niche_item: np.ndarray,
    ref_item_counts: np.ndarray,
    ref_total_nnz: int,
    test_c23_sc: Dict[int, np.ndarray],
    test_c23_prof: Dict[int, object],
    core23_engine: Core23ProdBudgetEngine,
    device: str,
) -> Tuple[dict, Dict[int, List[int]]]:
    """Train EDLAE(p=0.60)+Bridge + ALS++ + Mult-VAE++ + Day-0 Core3.0 Hybrid on `pos_mat` and evaluate on modern test users."""
    t0 = time.perf_counter()
    test_hists = [u.history for u in eval_test]
    n_u, _ = pos_mat.shape
    train_item_cnt = np.diff(pos_mat.tocsc().indptr).astype(np.int32)

    # Optimal Phase 2 EDLAE (p=0.60) with adaptive lambda for dataset scale + Zero-Shot SVD Content Bridge!
    edlae_lam = 80.0 if n_u < 15000 else (100.0 if n_u < 40000 else 120.0)
    edlae = EDLAEModel(n_items=catalog.n_items, reg_lambda=edlae_lam, dropout_p=0.60, min_item_interactions=3, device=device).fit(pos_mat)
    sc_e = edlae.score_batch(test_hists, mode="full", neg_penalty=0.20)
    U_ed_full, V_ed_br, _ = fit_edlae_svd_content_bridge(edlae, catalog.vectors, train_item_cnt, svd_rank=192, reg=30.0)
    rows_u, cols_u, vals_u = [], [], []
    for ri, h in enumerate(test_hists):
        idx_u, w_u = build_user_vector(catalog.n_items, h)
        for ii, ww in zip(idx_u, w_u):
            rows_u.append(ri); cols_u.append(int(ii)); vals_u.append(float(ww))
    u_mat = sp.csr_matrix((np.array(vals_u, dtype=np.float32), (np.array(rows_u, dtype=np.int32), np.array(cols_u, dtype=np.int32))), shape=(len(test_hists), catalog.n_items))
    sc_e_br = ((u_mat @ U_ed_full) @ V_ed_br.T).astype(np.float32)
    del edlae

    als = ALSPlusModel(
        n_items=catalog.n_items, factors=128, regularization=0.10, deg_reg_power=0.15,
        alpha=18.0, log_conf=True, iterations=12, seed=SEED, device=device,
    ).fit(pos_mat, content_vecs=catalog.vectors)
    sc_a_warm, _ = als.score_batch(test_hists, use_content_bridge=False)
    sc_a_br, _ = als.score_batch(test_hists, use_content_bridge=True)
    del als

    mvae_ep = 30 if n_u < 30000 else 22
    mvae = MultVAEPlusModel(
        n_items=catalog.n_items, hidden_dim=512, latent_dim=256, tau=0.12,
        epochs=mvae_ep, use_neg_channel=(neg_mat.nnz > 1000), seed=SEED, device=device,
    ).fit(pos_mat, train_ui_neg=neg_mat, content_vecs=catalog.vectors)
    sc_m_warm, _ = mvae.score_batch(test_hists, use_content_bridge=False)
    sc_m_br, _ = mvae.score_batch(test_hists, use_content_bridge=True)
    del mvae

    def _eval_scores(score_fn, label: str) -> Tuple[dict, Dict[int, List[int]]]:
        recs = {}
        for pos, u in enumerate(eval_test):
            recs[u.user_idx] = score_fn(pos, u)
        base = evaluate_p2_full(catalog, eval_test, recs, untrained_new_targets, is_untrained_new, ref_item_counts, ref_total_nnz)

        # Also measure post-2023-05-08 (Post-Bangumi15M Era) anime recall & hit rate!
        p23_u, p23_h, p23_r, p23_surf = 0, 0.0, 0.0, 0.0
        for u in eval_test:
            pt = post23_targets.get(u.user_idx)
            if not pt:
                continue
            p23_u += 1
            r_list = recs[u.user_idx][:20]
            p23_surf += sum(1 for i in r_list if is_post23_item[i])
            r_set = {catalog.idx_to_series[i] for i in r_list}
            h = len(r_set & pt)
            if h > 0:
                p23_h += 1.0
            p23_r += h / len(pt)

        base["post2023_era_anime"] = {
            "users_with_post2023_targets": p23_u,
            "post2023_hit20": round(p23_h / max(1, p23_u), 6),
            "post2023_recall20": round(p23_r / max(1, p23_u), 6),
            "mean_post2023_surfaced": round(p23_surf / max(1, p23_u), 4),
        }
        ov = base["overall"]
        p23 = base["post2023_era_anime"]
        ni = base["untrained_new_items"]
        print(
            f"    [{regime_name:18s} | {label:12s}] H20={ov['hit20']:.4f} R20={ov['recall20']:.4f} "
            f"N20={ov['ndcg20']:.4f} Unseen={base['by_split']['unseen_foldin']['ndcg20']:.4f} "
            f"| Post23_R20={p23['post2023_recall20']:.4f}(H={p23['post2023_hit20']:.4f},avg={p23['mean_post2023_surfaced']:.1f}) "
            f"| TrueNewH20={ni['new_hit20']:.4f} | NicheR={ov['long_tail_recall20']:.4f} Cov={ov['catalog_coverage20']:.4f}"
        )
        return base, recs

    # Individual models (all strictly on exists_mask!)
    res_e, _ = _eval_scores(lambda p, u: [i for i, _ in catalog.collapse_and_filter_scores(sc_e[p], u.history, top_k=20, allowed_item_mask=exists_mask)], "EDLAE")
    res_a, _ = _eval_scores(lambda p, u: [i for i, _ in catalog.collapse_and_filter_scores(sc_a_br[p], u.history, top_k=20, allowed_item_mask=exists_mask)], "ALS++_Br")
    res_m, _ = _eval_scores(lambda p, u: [i for i, _ in catalog.collapse_and_filter_scores(sc_m_br[p], u.history, top_k=20, allowed_item_mask=exists_mask)], "MultVAE++")

    # Unified Day-0 Hybrid Core 3.0 (exact Phase 2d architecture: EDLAE + MultVAE++ + ALS++ + Content-Bridge + Core 2.3)
    ex_idx = np.flatnonzero(exists_mask)

    def hybrid_score_row(pos: int, u: EvalUser) -> np.ndarray:
        valid = exists_mask.copy()
        for idx, _, _ in u.history:
            valid[idx] = False
        warm = valid & (train_item_cnt > 0)
        cold_i = valid & (train_item_cnt == 0)

        e_w = top_tail_norm_row(sc_e[pos], warm)
        m_w = top_tail_norm_row(sc_m_warm[pos], warm)
        a_w = top_tail_norm_row(sc_a_warm[pos], warm)
        c_a = top_tail_norm_row(test_c23_sc[u.user_idx], valid)

        w_c = 0.22 if len(u.history) <= 14 else (0.14 if len(u.history) <= 49 else 0.08)
        warm_sc = (1.0 - w_c) * (0.50 * e_w + 0.34 * m_w + 0.16 * a_w) + w_c * c_a

        m_n = top_tail_norm_row(sc_m_br[pos], cold_i)
        e_n = top_tail_norm_row(sc_e_br[pos], cold_i)
        a_n = top_tail_norm_row(sc_a_br[pos], cold_i)
        c_n = top_tail_norm_row(test_c23_sc[u.user_idx], cold_i)
        cold_sc = 0.42 * m_n + 0.26 * e_n + 0.14 * a_n + 0.18 * c_n
        return np.where(train_item_cnt == 0, 0.82 * cold_sc, warm_sc).astype(np.float32)

    res_hyb, hyb_recs = _eval_scores(
        lambda p, u: [i for i, _ in catalog.collapse_and_filter_scores(hybrid_score_row(p, u), u.history, top_k=20, allowed_item_mask=exists_mask)],
        "Hybrid_Core3",
    )
    res_pareto, pareto_recs = _eval_scores(
        lambda p, u: dcg_aware_pareto_rerank(
            catalog, core23_engine, test_c23_prof[u.user_idx], u.history, hybrid_score_row(p, u),
            is_untrained_new, is_niche_item, top_k=20, k_new_quota=2, k_niche_quota=3, mmr_lambda=0.92,
            allowed_indices=ex_idx,
        ),
        "Core3_Pareto",
    )
    coh_str = " | ".join(f"{k}:{v['ndcg20']:.4f}" for k, v in res_pareto["by_cohort"].items())
    print(f"    [{regime_name:18s} | Cohorts N20 ] {coh_str}")

    out = {
        "regime": regime_name,
        "train_users": int(pos_mat.shape[0]),
        "train_pos_nnz": int(pos_mat.nnz),
        "train_items_ge5": int((train_item_cnt >= 5).sum()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "models": {
            "EDLAE": res_e,
            "ALS_Plus_Bridge": res_a,
            "MultVAE_Plus_Bridge": res_m,
            "Hybrid_Core3": res_hyb,
            "Core3_Pareto": res_pareto,
        },
    }
    return out, pareto_recs


def main() -> None:
    P2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Phase 2 Step 3: Historical vs Fresh (2023-2026) vs Mixed Dataset Evaluation (device={device}) ===")

    catalog = Catalog.load()
    print("[1/5] Loading and auditing self-maintained fresh Bangumi v0 API shards...")
    df_fresh, fresh_audit = load_fresh_shards(catalog)
    (P2_RESULTS_DIR / "fresh_dataset_audit.json").write_text(
        json.dumps(fresh_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  Fresh dataset: {fresh_audit['unique_valid_users']:,} users, {fresh_audit['mapped_non_nsfw_rows']:,} non-NSFW rows, "
          f"window={fresh_audit['time_min_utc'][:10]}..{fresh_audit['time_max_utc'][:10]}")
    print(f"  Post-2023-05 anime coverage (pop>=100): >=1: {fresh_audit['post2023_05_coverage']['pop_ge100_ge1']*100:.1f}%, "
          f">=5: {fresh_audit['post2023_05_coverage']['pop_ge100_ge5']*100:.1f}%, >=20: {fresh_audit['post2023_05_coverage']['pop_ge100_ge20']*100:.1f}%")

    # Dynamic global temporal cutoff on fresh dataset: ~6 months before max timestamp (rounded to 1st of month)
    max_ts = int(df_fresh["ts"].max())
    max_date_str = datetime.fromtimestamp(max_ts, tz=timezone.utc).strftime("%Y-%m-%d")
    dt_cut = datetime.fromtimestamp(max_ts - 180 * 86400, tz=timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    t_cut_fresh = int(dt_cut.timestamp())
    t_cut_str = dt_cut.strftime("%Y-%m-%d")
    print(f"\n[2/5] Building Modern Global Temporal Cutoff Testbed (T_cut_fresh = {t_cut_str} UTC, catalog <= {max_date_str})...")

    exists_mask = np.array([(not s.nsfw) and ((not s.date) or (s.date <= max_date_str)) for s in catalog.subjects], dtype=bool)
    is_post23_item = exists_mask & np.array([bool(s.date) and (s.date >= POST_B15M_DATE) for s in catalog.subjects], dtype=bool)
    is_untrained_new = exists_mask & np.array([bool(s.date) and (s.date >= t_cut_str) for s in catalog.subjects], dtype=bool)

    df_fresh = df_fresh.sort_values(["anon_user_hash", "ts", "item_idx"], kind="mergesort")
    u_codes, u_uniques = pd.factorize(df_fresh["anon_user_hash"].values, sort=False)
    n_f_users = len(u_uniques)
    u_cnt = np.bincount(u_codes, minlength=n_f_users)
    u_off = np.zeros(n_f_users + 1, dtype=np.int64)
    np.cumsum(u_cnt, out=u_off[1:])

    i_arr = df_fresh["item_idx"].values
    s_arr = df_fresh["status"].values
    r_arr = df_fresh["rating"].values
    t_arr = df_fresh["ts"].values

    item_entry_idx = catalog.entry_idx_for_item
    is_pos_elig = ((s_arr == STATUS_COLLECT) | (s_arr == STATUS_DOING)) & ((r_arr == 0) | (r_arr >= 7)) & (item_entry_idx[i_arr] >= 0)
    is_pre = (t_arr < t_cut_fresh) & (~is_untrained_new[i_arr])
    is_post = t_arr >= t_cut_fresh

    pre_u_cnt = np.bincount(u_codes[is_pre], minlength=n_f_users)
    post_pos_u_cnt = np.bincount(u_codes[is_post & is_pos_elig], minlength=n_f_users)
    cand_u = np.flatnonzero((pre_u_cnt >= 5) & (post_pos_u_cnt >= 1))
    print(f"  Eligible modern test candidates (>=5 pre-{t_cut_str} items & >=1 future positive): {len(cand_u):,}")

    rng = np.random.default_rng(SEED + 606)
    perm_u = rng.permutation(cand_u)
    cohorts: Dict[str, List[int]] = {"cold_5_14": [], "medium_15_49": [], "active_50_199": [], "heavy_200+": []}
    user_cache: Dict[int, dict] = {}
    cap_per_cohort = 700

    for u in perm_u:
        if all(len(v) >= cap_per_cohort for v in cohorts.values()):
            break
        lo, hi = u_off[u], u_off[u + 1]
        ui, us, ur, ut = i_arr[lo:hi], s_arr[lo:hi], r_arr[lo:hi], t_arr[lo:hi]
        upos, upre, upost = is_pos_elig[lo:hi], is_pre[lo:hi], is_post[lo:hi]

        pre_entered_sk, pre_pos_sk = set(), set()
        hist, hist_ts = [], []
        for k in range(hi - lo):
            if not upre[k]:
                continue
            idx, st, rt = int(ui[k]), int(us[k]), float(ur[k])
            hist.append((idx, st, rt))
            hist_ts.append(float(ut[k]))
            if st in (2, 3, 4, 5):
                pre_entered_sk.add(catalog.idx_to_series[idx])
            if upos[k]:
                pre_pos_sk.add(catalog.idx_to_series[idx])
        n_pre = len(pre_pos_sk)
        if n_pre < 5:
            continue
        coh = "cold_5_14" if n_pre <= 14 else ("medium_15_49" if n_pre <= 49 else ("active_50_199" if n_pre <= 199 else "heavy_200+"))
        if len(cohorts[coh]) >= cap_per_cohort:
            continue

        t_sk, t_ent, t_post23, t_unew = set(), set(), set(), set()
        sk_first: Dict[str, int] = {}
        for k in range(hi - lo):
            if not (upost[k] and upos[k]):
                continue
            idx = int(ui[k])
            e_idx = int(item_entry_idx[idx])
            if e_idx < 0:
                continue
            sk = catalog.idx_to_series[e_idx]
            if sk in pre_entered_sk:
                continue
            t_sk.add(sk)
            t_ent.add(e_idx)
            if sk not in sk_first or int(ut[k]) < sk_first[sk]:
                sk_first[sk] = int(ut[k])
            if is_post23_item[e_idx] or is_post23_item[idx]:
                t_post23.add(sk)
            if is_untrained_new[e_idx] or is_untrained_new[idx]:
                t_unew.add(sk)
        if not t_sk:
            continue
        if len(t_sk) > 15:
            kept = {sk for sk, _ in sorted(sk_first.items(), key=lambda x: (x[1], x[0]))[:15]}
            t_sk = kept
            t_ent = {catalog.series_to_entry_idx[sk] for sk in kept if sk in catalog.series_to_entry_idx}
            t_post23 &= kept
            t_unew &= kept
        cohorts[coh].append(int(u))
        user_cache[int(u)] = {
            "cohort": coh, "hash": str(u_uniques[u]),
            "history": hist, "history_ts": hist_ts,
            "target_series": t_sk, "target_entries": t_ent,
            "post23_targets": t_post23, "unew_targets": t_unew,
        }

    test_in_u, test_un_u = set(), set()
    for coh, lst in cohorts.items():
        n_a = len(lst)
        n_in = min(375, int(n_a * 0.55))
        n_un = min(250, n_a - n_in)
        test_in_u.update(lst[:n_in])
        test_un_u.update(lst[n_in : n_in + n_un])
        print(f"    Cohort {coh:14s}: {n_a:,} eligible -> {n_in} in-train + {n_un} unseen")

    unseen_hashes = {user_cache[u]["hash"] for u in test_un_u}
    df_fresh_train = df_fresh.loc[is_pre & (~df_fresh["anon_user_hash"].isin(unseen_hashes))].copy()
    print(f"  Fresh pre-{t_cut_str} training slice: {df_fresh_train['anon_user_hash'].nunique():,} users, {len(df_fresh_train):,} rows")

    # Compute T_cut_fresh-safe metadata strictly from pre-T_cut_fresh ratings!
    fresh_item_counts = np.bincount(df_fresh_train["item_idx"].values, minlength=catalog.n_items).astype(np.int32)
    inter_c = fresh_item_counts[fresh_item_counts > 0]
    tail_p80 = int(np.percentile(inter_c, 80)) if len(inter_c) > 0 else 5
    is_niche_item = (~is_untrained_new) & (fresh_item_counts > 0) & (fresh_item_counts <= tail_p80) & (catalog.rating_totals < 2000)

    # Assemble EvalUser list
    eval_test: List[EvalUser] = []
    post23_targets_map: Dict[int, Set[str]] = {}
    unew_targets_map: Dict[int, Set[str]] = {}
    for u_set, is_un in ((test_in_u, False), (test_un_u, True)):
        for u in sorted(u_set):
            rec = user_cache[u]
            tail_sks = {
                sk for sk in rec["target_series"]
                if (e_i := catalog.series_to_entry_idx.get(sk, -1)) >= 0 and is_niche_item[e_i]
            }
            eval_test.append(EvalUser(
                user_idx=int(u),
                raw_user_id=-1 if is_un else int(u),
                cohort=rec["cohort"],
                is_unseen=is_un,
                history=rec["history"],
                target_series=rec["target_series"],
                target_entries=rec["target_entries"],
                tail_target_series=tail_sks,
                dominant_tags=user_dominant_tags(catalog, rec["history"], top_n=5),
                history_timestamps=rec["history_ts"],
                eval_now_ts=float(t_cut_fresh),
            ))
            if rec["post23_targets"]:
                post23_targets_map[int(u)] = rec["post23_targets"]
            if rec["unew_targets"]:
                unew_targets_map[int(u)] = rec["unew_targets"]

    print(f"  Modern Test Set: {len(eval_test):,} users ({len(test_in_u)} in-train, {len(test_un_u)} unseen) | "
          f"w/ Post-2023 targets: {len(post23_targets_map):,} | w/ Untrained >={t_cut_str} targets: {len(unew_targets_map):,}")

    # Precompute T_cut_fresh-safe Core 2.3 baseline
    pre_r_mask = is_pre & (r_arr >= 1) & (r_arr <= 10)
    pre_r_cnt = np.bincount(i_arr[pre_r_mask], minlength=catalog.n_items).astype(np.int32)
    pre_r_sum = np.bincount(i_arr[pre_r_mask], weights=r_arr[pre_r_mask].astype(np.float64), minlength=catalog.n_items)
    tcut_sc = np.where(pre_r_cnt >= 3, pre_r_sum / np.maximum(1, pre_r_cnt), 6.5).astype(np.float32)
    tcut_votes = np.where(is_untrained_new, 0, pre_r_cnt).astype(np.int32)
    tcut_bayes_q = np.clip((tcut_votes * tcut_sc + 50.0 * 6.5) / (tcut_votes + 50.0) / 10.0, 0.0, 1.0).astype(np.float32)

    core23_engine = Core23ProdBudgetEngine(catalog, tcut_bayes_q, tcut_votes)
    test_c23_prof, test_c23_sc, c23_recs = {}, {}, {}
    for u in eval_test:
        p = core23_engine.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        sc = core23_engine.score_all_tcut(p, seed=SEED)
        test_c23_prof[u.user_idx] = p
        test_c23_sc[u.user_idx] = sc
        c23_recs[u.user_idx] = [i for i, _ in core23_engine.recommend(u.history, top_k=20, use_mmr=True, allowed_item_mask=exists_mask, precomputed_scores=sc, profile=p)]

    ref_total_nnz = int(fresh_item_counts.sum())
    c23_eval = evaluate_p2_full(catalog, eval_test, c23_recs, unew_targets_map, is_untrained_new, fresh_item_counts, ref_total_nnz)
    p23_h, p23_r, p23_s = [], [], []
    for u in eval_test:
        pt = post23_targets_map.get(u.user_idx)
        if pt:
            rl = c23_recs[u.user_idx][:20]
            p23_s.append(sum(1 for i in rl if is_post23_item[i]))
            h = len({catalog.idx_to_series[i] for i in rl} & pt)
            p23_h.append(1.0 if h > 0 else 0.0)
            p23_r.append(h / len(pt))
    c23_eval["post2023_era_anime"] = {
        "users_with_post2023_targets": len(p23_h),
        "post2023_hit20": round(float(np.mean(p23_h)), 6),
        "post2023_recall20": round(float(np.mean(p23_r)), 6),
        "mean_post2023_surfaced": round(float(np.mean(p23_s)), 4),
    }
    print(f"  [Core23 ContentOnly] H20={c23_eval['overall']['hit20']:.4f} R20={c23_eval['overall']['recall20']:.4f} "
          f"N20={c23_eval['overall']['ndcg20']:.4f} | Post23_R20={c23_eval['post2023_era_anime']['post2023_recall20']:.4f} "
          f"| TrueNewH20={c23_eval['untrained_new_items']['new_hit20']:.4f}")

    # Load historical Bangumi15M
    print("\n[3/5] Loading full Historical Bangumi15M (2008..2023-05) for Historical & Mixed regimes...")
    df_b15m = load_bangumi15m_full(catalog)
    df_mixed = pd.concat([
        df_b15m[["anon_user_hash", "item_idx", "status", "rating", "ts"]],
        df_fresh_train[["anon_user_hash", "item_idx", "status", "rating", "ts"]],
    ], ignore_index=True)

    # Evaluate all 6 data regimes on the EXACT SAME modern test users!
    print("\n[4/5] Training & Evaluating All 6 Data Regimes (Historical vs Fresh vs Mixed + Time Decay)...")
    regime_specs = [
        ("Historical_B15M", df_b15m, None),
        ("Fresh_Unweighted", df_fresh_train, None),
        ("Fresh_Decay3y", df_fresh_train, 3.0),
        ("Mixed_Unweighted", df_mixed, None),
        ("Mixed_Decay3y", df_mixed, 3.0),
        ("Mixed_Decay2y", df_mixed, 2.0),
    ]

    regime_results = {}
    regime_pareto_recs = {}
    for rname, rdf, hl in regime_specs:
        print(f"\n  --- Regime: {rname} (half_life={hl}) ---")
        pos_m, neg_m = build_csr_from_df(rdf, catalog.n_items, ref_ts=t_cut_fresh, half_life_years=hl)
        res_r, precs = evaluate_modern_regime(
            rname, pos_m, neg_m, catalog, exists_mask, eval_test, post23_targets_map, unew_targets_map,
            is_post23_item, is_untrained_new, is_niche_item, fresh_item_counts, ref_total_nnz,
            test_c23_sc, test_c23_prof, core23_engine, device,
        )
        regime_results[rname] = res_r
        if rname in ("Historical_B15M", "Fresh_Decay3y", "Mixed_Decay3y"):
            regime_pareto_recs[rname] = precs

    # Fresh Dataset Scale Curve (on unseen modern users!)
    print("\n[5/5] Fresh Dataset User-Scale Curve (2k / 5k / 10k / Full Fresh) on Modern Unseen Users...")
    all_fresh_tr_u = df_fresh_train["anon_user_hash"].unique()
    unseen_eval = [u for u in eval_test if u.is_unseen]
    unseen_hists = [u.history for u in unseen_eval]
    scale_curve = {}
    for k_u in (2000, 5000, 10000, len(all_fresh_tr_u)):
        if k_u > len(all_fresh_tr_u):
            continue
        label = f"fresh_{k_u}" if k_u < len(all_fresh_tr_u) else f"fresh_full_{len(all_fresh_tr_u)}"
        if k_u < len(all_fresh_tr_u):
            sub_u = set(rng.choice(all_fresh_tr_u, size=k_u, replace=False))
            sub_df = df_fresh_train[df_fresh_train["anon_user_hash"].isin(sub_u)]
        else:
            sub_df = df_fresh_train
        pos_s, _ = build_csr_from_df(sub_df, catalog.n_items, ref_ts=t_cut_fresh, half_life_years=3.0)
        lam = 80.0 if k_u <= 5000 else 100.0
        ed = EDLAEModel(n_items=catalog.n_items, reg_lambda=lam, dropout_p=0.60, min_item_interactions=3, device=device).fit(pos_s)
        sc = ed.score_batch(unseen_hists, mode="full", neg_penalty=0.20)
        recs = {u.user_idx: [i for i, _ in catalog.collapse_and_filter_scores(sc[pos], u.history, top_k=20, allowed_item_mask=exists_mask)] for pos, u in enumerate(unseen_eval)}
        ev = evaluate_p2_full(catalog, unseen_eval, recs, unew_targets_map, is_untrained_new, fresh_item_counts, ref_total_nnz)
        p23_r = []
        for u in unseen_eval:
            pt = post23_targets_map.get(u.user_idx)
            if pt:
                p23_r.append(len({catalog.idx_to_series[i] for i in recs[u.user_idx][:20]} & pt) / len(pt))
        scale_curve[label] = {
            "n_train_users": int(pos_s.shape[0]),
            "n_train_nnz": int(pos_s.nnz),
            "unseen_ndcg20": ev["overall"]["ndcg20"],
            "unseen_hit20": ev["overall"]["hit20"],
            "unseen_recall20": ev["overall"]["recall20"],
            "post2023_recall20": round(float(np.mean(p23_r)), 4),
            "niche_recall20": ev["overall"]["long_tail_recall20"],
            "cov20": ev["overall"]["catalog_coverage20"],
        }
        print(f"    [SCALE {label:16s}] Unseen NDCG@20={ev['overall']['ndcg20']:.4f} Rec@20={ev['overall']['recall20']:.4f} "
              f"Post23_Rec={np.mean(p23_r):.4f} Niche={ev['overall']['long_tail_recall20']:.4f} Cov={ev['overall']['catalog_coverage20']:.4f}")
        del ed, sc

    # Qualitative 2024-2026 Modern Recommendation Cases
    modern_cases = [u for u in eval_test if u.is_unseen and len(post23_targets_map.get(u.user_idx, set())) >= 2][:5]
    md = [
        "# Recommendation Core 3.0 现代新番对照样例（历史 2023 数据 vs 自维护 2023–2026 新数据 vs 混合衰减）",
        "",
        f"现代全局时间切分：`T_cut_fresh = {t_cut_str} UTC`；测试集均为严格 `Unseen Fold-In` 真实活跃用户，展示各数据方案对 **2023–2026 新番** 的真实召回差异。",
        "- `[HIT]`：命中用户未来真实观看系列",
        "- `[23+新番]`：`2023-05-08` 以后首播（Bangumi15M 盲区动画）",
        "",
    ]
    for ci, u in enumerate(modern_cases, start=1):
        md.append(f"## 现代案例 {ci}：分层 `{u.cohort}`（历史 `{len(u.history)}` 部，未参与训练）")
        md.append("")
        pos_h = sorted([(i, r) for i, st, r in u.history if st in (2, 3) and (r == 0 or r >= 7)], key=lambda x: (-x[1], -catalog.rating_totals[x[0]]))
        md.append("- **历史代表收藏**：" + "、".join(f"《{catalog.subjects[i].display_title}》({int(r)}分)" if r > 0 else f"《{catalog.subjects[i].display_title}》" for i, r in pos_h[:8]))
        md.append("- **真实未来观看目标**：" + "、".join(
            f"《{catalog.subjects[e].display_title}》{'[23+新番]' if is_post23_item[e] else ''}" for e in sorted(u.target_entries)
        ))
        md.append("")
        md.append("| 排名 | Historical Only (Bangumi15M 2023) | Fresh Only (自维护 2023–2026) | Mixed + 3年衰减 (最优融合) |")
        md.append("|---:|---|---|---|")
        c_hist = regime_pareto_recs["Historical_B15M"][u.user_idx][:10]
        c_fresh = regime_pareto_recs["Fresh_Decay3y"][u.user_idx][:10]
        c_mix = regime_pareto_recs["Mixed_Decay3y"][u.user_idx][:10]
        for r in range(10):
            cells = []
            for lst in (c_hist, c_fresh, c_mix):
                if r < len(lst):
                    idx = lst[r]
                    sk = catalog.idx_to_series[idx]
                    tag = (" **[HIT]**" if sk in u.target_series else "") + (" `[23+新番]`" if is_post23_item[idx] else "")
                    cells.append(f"《{catalog.subjects[idx].display_title}》{tag}")
                else:
                    cells.append("-")
            md.append(f"| {r+1} | " + " | ".join(cells) + " |")
        md.append("")
    (P2_RESULTS_DIR / "qualitative_cases_2026.md").write_text("\n".join(md), encoding="utf-8")

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "t_cut_fresh_utc": f"{t_cut_str}T00:00:00Z",
        "test_users": len(eval_test),
        "test_in_train": len(test_in_u),
        "test_unseen_foldin": len(test_un_u),
        "users_with_post2023_targets": len(post23_targets_map),
        "users_with_untrained_new_targets": len(unew_targets_map),
        "core23_content_baseline": c23_eval,
        "regimes": regime_results,
        "fresh_scale_curve": scale_curve,
    }
    (P2_RESULTS_DIR / "fresh_vs_historical_eval.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nPhase 2 Step 3 complete! Saved results to {P2_RESULTS_DIR}")


if __name__ == "__main__":
    main()
