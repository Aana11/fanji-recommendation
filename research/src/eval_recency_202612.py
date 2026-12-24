"""Reproducible Evaluation for Soft Relative Recency & Vectorized CPU Serving (2026-12).

Evaluates the ACTUAL production `fanji_rec.pack.Core30ServingEngine.recommend_one()` code path
(zero duplicated CF scoring logic) on three zero-leakage benchmarks:
  1. Track B Fresh 2026 (T_cut=2026-06-01, N=2,473, 1,000 unseen fold-in)
  2. Track B Mixed 2026 (T_cut=2026-06-01, N=2,473, 1,000 unseen fold-in)
  3. Track A Bangumi15M 2022-07 (T_cut=2022-07-01, N=5,000)

Compares:
  - baseline_off:        inference_recency_half_life_years=0.0
  - shipped_hl1y_f50:    inference_recency_half_life_years=1.0, inference_recency_floor=0.50

Also verifies:
  - 0 invariants (NSFW, duplicate series, entered-series leak, wish leak) & full-20 rate
  - 6/6 SAMPLE_PERSONAS undated neutrality (exact equality with decay off vs on)
  - End-to-end pure-CPU latency (mean / P50 / P95 / P99) with real `fanji_rec.core23.Core23Engine`
    at 1 thread and 4 concurrent threads: legacy unvectorized loops vs shipped vectorized CSR.

Example usage (from fanji-recommendation root, with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1):
  PYTHONPATH=. python research/src/eval_recency_202612.py \
    --work-dir ../research/_rec_v3_work \
    --out-json research/results/recency_202612/eval_recency_202612.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_DIR = REPO_ROOT / "research"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from fanji_rec.catalog import Catalog
from fanji_rec.core23 import Core23Engine
from fanji_rec.pack import Core30ServingEngine
from fanji_rec.scoring import build_negative_indices, build_user_vector
from fanji_rec.serving.server import SAMPLE_PERSONAS

from src.config import SEED, STATUS_COLLECT, STATUS_DOING
from src.evaluator import EvalUser, user_dominant_tags
from src.p2_02_deep_experiments import evaluate_p2_full
from src.p2_models_advanced import Core23ProdBudgetEngine

YEAR = 365.25 * 86400.0
POST_B15M_DATE = "2023-05-08"
TEST_END_2023 = "2023-05-07"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _pcts(vals: List[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return {}
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


def _dual_gate_info(history, timestamps, now_ts: float, rec_days=90, old_years=3.0, min_rec=10, min_old=10):
    r_idxs, o_idxs = [], []
    for (idx, st, rt), ts in zip(history, timestamps):
        if st in (2, 3) and (rt <= 0 or rt > 4) and 0 < ts <= now_ts:
            age = now_ts - ts
            if age <= rec_days * 86400.0:
                r_idxs.append(idx)
            elif age >= old_years * YEAR:
                o_idxs.append(idx)
    return (len(r_idxs) >= min_rec and len(o_idxs) >= min_old), r_idxs, o_idxs


def _bootstrap_ci_delta(a_vals: np.ndarray, b_vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    n = len(a_vals)
    if n == 0:
        return {"n": 0, "base_mean": 0.0, "cand_mean": 0.0, "abs_diff": 0.0, "rel_pct": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_boot_two_sided": 1.0}
    diff = b_vals - a_vals
    mean_d = float(diff.mean())
    base_m = float(a_vals.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_pos = float((boot >= 0).mean())
    p_neg = float((boot <= 0).mean())
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "n": int(n),
        "base_mean": round(base_m, 6),
        "cand_mean": round(float(b_vals.mean()), 6),
        "abs_diff": round(mean_d, 6),
        "rel_pct": round(mean_d / max(1e-12, base_m) * 100.0, 2) if base_m > 0 else 0.0,
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "p_boot_two_sided": round(p_two, 4),
    }


def _load_fresh_shards_from(shards_dir: Path, catalog: Catalog) -> pd.DataFrame:
    shards = sorted(shards_dir.glob("shard_*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No Parquet shards found in {shards_dir}")
    df = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    df = df.sort_values("updated_at", kind="mergesort")
    df = df.drop_duplicates(subset=["anon_user_hash", "subject_id"], keep="last")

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

    min_valid_ts = int(datetime(2008, 1, 1, tzinfo=timezone.utc).timestamp())
    now_cap = int(time.time()) + 86400 * 7
    return df[(df["ts"] >= min_valid_ts) & (df["ts"] <= now_cap)].copy()


def _build_track_b(catalog: Catalog, shards_dir: Path):
    df_fresh = _load_fresh_shards_from(shards_dir, catalog)
    max_ts = int(df_fresh["ts"].max())
    max_date_str = datetime.fromtimestamp(max_ts, tz=timezone.utc).strftime("%Y-%m-%d")
    dt_cut = datetime.fromtimestamp(max_ts - 180 * 86400, tz=timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    t_cut_fresh = int(dt_cut.timestamp())
    t_cut_str = dt_cut.strftime("%Y-%m-%d")

    exists_2026 = np.array([(not s.nsfw) and ((not s.date) or (s.date <= max_date_str)) for s in catalog.subjects], dtype=bool)
    is_post23 = exists_2026 & np.array([bool(s.date) and (s.date >= POST_B15M_DATE) for s in catalog.subjects], dtype=bool)
    is_unew_2026 = exists_2026 & np.array([bool(s.date) and (s.date >= t_cut_str) for s in catalog.subjects], dtype=bool)

    df_fresh = df_fresh.sort_values(["anon_user_hash", "ts", "item_idx"], kind="mergesort")
    u_codes, u_uniques = pd.factorize(df_fresh["anon_user_hash"].values, sort=False)
    n_fu = len(u_uniques)
    u_cnt = np.bincount(u_codes, minlength=n_fu)
    u_off = np.zeros(n_fu + 1, dtype=np.int64)
    np.cumsum(u_cnt, out=u_off[1:])

    i_arr, s_arr, r_arr, t_arr = df_fresh["item_idx"].values, df_fresh["status"].values, df_fresh["rating"].values, df_fresh["ts"].values
    item_entry = catalog.entry_idx_for_item
    is_pos_e = ((s_arr == STATUS_COLLECT) | (s_arr == STATUS_DOING)) & ((r_arr == 0) | (r_arr >= 7)) & (item_entry[i_arr] >= 0)
    is_pre = (t_arr < t_cut_fresh) & (~is_unew_2026[i_arr])
    is_post = t_arr >= t_cut_fresh

    cand_u = np.flatnonzero((np.bincount(u_codes[is_pre], minlength=n_fu) >= 5) & (np.bincount(u_codes[is_post & is_pos_e], minlength=n_fu) >= 1))
    rng = np.random.default_rng(SEED + 606)
    cohorts: Dict[str, List[int]] = {"cold_5_14": [], "medium_15_49": [], "active_50_199": [], "heavy_200+": []}
    ucache: Dict[int, dict] = {}
    for u in rng.permutation(cand_u):
        if all(len(v) >= 700 for v in cohorts.values()):
            break
        lo, hi = u_off[u], u_off[u + 1]
        ui, us, ur, ut = i_arr[lo:hi], s_arr[lo:hi], r_arr[lo:hi], t_arr[lo:hi]
        upos, upre, upost = is_pos_e[lo:hi], is_pre[lo:hi], is_post[lo:hi]
        pre_ent, pre_pos, hist, hist_ts = set(), set(), [], []
        for k in range(hi - lo):
            if not upre[k]:
                continue
            idx, st, rt = int(ui[k]), int(us[k]), float(ur[k])
            hist.append((idx, st, rt))
            hist_ts.append(float(ut[k]))
            if st in (2, 3, 4, 5):
                pre_ent.add(catalog.idx_to_series[idx])
            if upos[k]:
                pre_pos.add(catalog.idx_to_series[idx])
        if len(pre_pos) < 5:
            continue
        coh = "cold_5_14" if len(pre_pos) <= 14 else ("medium_15_49" if len(pre_pos) <= 49 else ("active_50_199" if len(pre_pos) <= 199 else "heavy_200+"))
        if len(cohorts[coh]) >= 700:
            continue
        t_sk, t_ent, t_p23, t_un = set(), set(), set(), set()
        sk_f: Dict[str, int] = {}
        for k in range(hi - lo):
            if not (upost[k] and upos[k]):
                continue
            idx = int(ui[k])
            e_idx = int(item_entry[idx])
            if e_idx < 0:
                continue
            sk = catalog.idx_to_series[e_idx]
            if sk in pre_ent:
                continue
            t_sk.add(sk)
            t_ent.add(e_idx)
            if sk not in sk_f or int(ut[k]) < sk_f[sk]:
                sk_f[sk] = int(ut[k])
            if is_post23[e_idx] or is_post23[idx]:
                t_p23.add(sk)
            if is_unew_2026[e_idx] or is_unew_2026[idx]:
                t_un.add(sk)
        if not t_sk:
            continue
        if len(t_sk) > 15:
            kept = {sk for sk, _ in sorted(sk_f.items(), key=lambda x: (x[1], x[0]))[:15]}
            t_sk = kept
            t_ent = {catalog.series_to_entry_idx[sk] for sk in kept if sk in catalog.series_to_entry_idx}
            t_p23 &= kept
            t_un &= kept
        cohorts[coh].append(int(u))
        ucache[int(u)] = {"cohort": coh, "hash": str(u_uniques[u]), "history": hist, "history_ts": hist_ts, "target_series": t_sk, "target_entries": t_ent, "post23_targets": t_p23, "unew_targets": t_un}

    test_in_u, test_un_u = set(), set()
    for lst in cohorts.values():
        n_in = min(375, int(len(lst) * 0.55))
        n_un = min(250, len(lst) - n_in)
        test_in_u.update(lst[:n_in])
        test_un_u.update(lst[n_in : n_in + n_un])

    unseen_hashes = {ucache[u]["hash"] for u in test_un_u}
    df_fresh_tr = df_fresh.loc[is_pre & (~df_fresh["anon_user_hash"].isin(unseen_hashes))].copy()
    fresh_icnt = np.bincount(df_fresh_tr["item_idx"].values, minlength=catalog.n_items).astype(np.int32)
    tail_p80_26 = int(np.percentile(fresh_icnt[fresh_icnt > 0], 80))
    is_niche_26 = (~is_unew_2026) & (fresh_icnt > 0) & (fresh_icnt <= tail_p80_26) & (catalog.rating_totals < 2000)

    eval_users: List[EvalUser] = []
    p23_map, unew_map = {}, {}
    for u_set, is_un in ((test_in_u, False), (test_un_u, True)):
        for u in sorted(u_set):
            rec = ucache[u]
            tail_sks = {sk for sk in rec["target_series"] if (ei := catalog.series_to_entry_idx.get(sk, -1)) >= 0 and is_niche_26[ei]}
            eval_users.append(EvalUser(
                user_idx=int(u), raw_user_id=-1 if is_un else int(u), cohort=rec["cohort"], is_unseen=is_un,
                history=rec["history"], target_series=rec["target_series"], target_entries=rec["target_entries"],
                tail_target_series=tail_sks, dominant_tags=user_dominant_tags(catalog, rec["history"], top_n=5),
                history_timestamps=rec["history_ts"], eval_now_ts=float(t_cut_fresh),
            ))
            if rec["post23_targets"]:
                p23_map[int(u)] = rec["post23_targets"]
            if rec["unew_targets"]:
                unew_map[int(u)] = rec["unew_targets"]

    pre_rm = is_pre & (r_arr >= 1) & (r_arr <= 10)
    pre_rc = np.bincount(i_arr[pre_rm], minlength=catalog.n_items).astype(np.int32)
    pre_rs = np.bincount(i_arr[pre_rm], weights=r_arr[pre_rm].astype(np.float64), minlength=catalog.n_items)
    tcut_sc_26 = np.where(pre_rc >= 3, pre_rs / np.maximum(1, pre_rc), 6.5).astype(np.float32)
    tcut_v_26 = np.where(is_unew_2026, 0, pre_rc).astype(np.int32)
    tcut_bq_26 = np.clip((tcut_v_26 * tcut_sc_26 + 50.0 * 6.5) / (tcut_v_26 + 50.0) / 10.0, 0.0, 1.0).astype(np.float32)
    core23_b = Core23ProdBudgetEngine(catalog, tcut_bq_26, tcut_v_26)

    c23_prof_b, c23_sc_b = {}, {}
    for u in eval_users:
        p = core23_b.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        c23_prof_b[u.user_idx] = p
        c23_sc_b[u.user_idx] = core23_b.score_all_tcut(p, seed=SEED)

    return eval_users, unew_map, is_unew_2026, is_niche_26, exists_2026, fresh_icnt, int(fresh_icnt.sum()), core23_b, c23_sc_b, c23_prof_b, p23_map, is_post23, t_cut_str


def _evaluate_track_with_production_engine(
    track_name: str,
    catalog: Catalog,
    engine: Core30ServingEngine,
    eval_users: List[EvalUser],
    new_targets: Dict[int, Set[str]],
    is_new_item: np.ndarray,
    is_niche_item: np.ndarray,
    exists_mask: np.ndarray,
    item_counts_eval: np.ndarray,
    total_nnz_eval: int,
    c23_sc_map: Dict[int, np.ndarray],
    c23_prof_map: Dict[int, object],
    half_life_years: float,
    floor: float,
    post23_targets: Optional[Dict[int, Set[str]]] = None,
    is_post23_item: Optional[np.ndarray] = None,
) -> dict:
    t0 = time.perf_counter()
    print(f"\n=== {track_name} (N={len(eval_users)}, hl={half_life_years}, floor={floor}) ===")
    als_n = engine._als_norm
    discounts = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))

    dual_90_10: Set[int] = set()
    als_cos_by_u: Dict[int, float] = {}
    recent_targets_by_u: Dict[int, Set[str]] = {}
    old_targets_by_u: Dict[int, Set[str]] = {}
    non_dual_active: Set[int] = set()
    for u in eval_users:
        ok_d, r90, o3y = _dual_gate_info(u.history, u.history_timestamps, float(u.eval_now_ts), 90, 3.0, 10, 10)
        if ok_d:
            dual_90_10.add(u.user_idx)
            vr = als_n[r90].mean(axis=0)
            vo = als_n[o3y].mean(axis=0)
            vr /= max(1e-12, float(np.linalg.norm(vr)))
            vo /= max(1e-12, float(np.linalg.norm(vo)))
            als_cos_by_u[u.user_idx] = float(np.dot(vr, vo))
            rt_set, ot_set = set(), set()
            for sk in u.target_series:
                e_idx = catalog.series_to_entry_idx.get(sk, -1)
                if e_idx < 0:
                    continue
                if float(np.dot(als_n[e_idx], vr)) > float(np.dot(als_n[e_idx], vo)):
                    rt_set.add(sk)
                else:
                    ot_set.add(sk)
            recent_targets_by_u[u.user_idx] = rt_set
            old_targets_by_u[u.user_idx] = ot_set
        elif u.cohort in ("active_50_199", "heavy_200+"):
            non_dual_active.add(u.user_idx)

    cos_vals = np.array([als_cos_by_u[u] for u in sorted(dual_90_10)], dtype=np.float64)
    p35, p65 = (float(np.percentile(cos_vals, 35)), float(np.percentile(cos_vals, 65))) if len(cos_vals) > 0 else (0.0, 1.0)
    dual_shifted = {u for u, c in als_cos_by_u.items() if c <= p35}
    dual_stable = {u for u, c in als_cos_by_u.items() if c >= p65}

    configs = [
        ("baseline_off", 0.0, floor),
        ("shipped_hl1y_f50", half_life_years, floor),
    ]
    recs_by_cfg: Dict[str, Dict[int, List[int]]] = {}
    orig_hl = engine.cfg["inference_recency_half_life_years"]
    orig_fl = engine.cfg["inference_recency_floor"]
    try:
        for cname, hl, fl in configs:
            engine.cfg["inference_recency_half_life_years"] = hl
            engine.cfg["inference_recency_floor"] = fl
            recs: Dict[int, List[int]] = {}
            for u in eval_users:
                r_list, _ = engine.recommend_one(
                    u.history,
                    top_k=20,
                    algorithm="pareto",
                    budget=500,
                    is_new_item=is_new_item,
                    is_niche_item=is_niche_item,
                    exists_mask=exists_mask,
                    c23_scores=c23_sc_map[u.user_idx],
                    c23_profile=c23_prof_map[u.user_idx],
                    timestamps=u.history_timestamps,
                    now_ts=u.eval_now_ts,
                )
                recs[u.user_idx] = r_list
            recs_by_cfg[cname] = recs
    finally:
        engine.cfg["inference_recency_half_life_years"] = orig_hl
        engine.cfg["inference_recency_floor"] = orig_fl

    def user_arrays(recs: Dict[int, List[int]], subset_ids: Optional[Set[int]] = None, target_override: Optional[Dict[int, Set[str]]] = None):
        hits, recalls, ndcgs = [], [], []
        for u in eval_users:
            uid = u.user_idx
            if subset_ids is not None and uid not in subset_ids:
                continue
            tset = target_override.get(uid, set()) if target_override is not None else u.target_series
            if not tset:
                continue
            rl = recs[uid][:20]
            seen_s = set()
            dcg = 0.0
            nh = 0
            for pos, i in enumerate(rl):
                sk = catalog.idx_to_series[i]
                if sk in tset and sk not in seen_s:
                    seen_s.add(sk)
                    nh += 1
                    dcg += discounts[pos]
            idcg = float(discounts[: min(20, len(tset))].sum())
            hits.append(1.0 if nh > 0 else 0.0)
            recalls.append(nh / len(tset))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        return np.array(hits), np.array(recalls), np.array(ndcgs)

    base_r = recs_by_cfg["baseline_off"]
    b_ov_h, b_ov_r, b_ov_n = user_arrays(base_r)
    b_du_h, b_du_r, b_du_n = user_arrays(base_r, dual_90_10)
    b_sh_h, b_sh_r, b_sh_n = user_arrays(base_r, dual_shifted)
    b_st_h, b_st_r, b_st_n = user_arrays(base_r, dual_stable)
    b_nd_h, b_nd_r, b_nd_n = user_arrays(base_r, non_dual_active)
    b_du_rec_h, b_du_rec_r, b_du_rec_n = user_arrays(base_r, dual_90_10, recent_targets_by_u)
    b_du_old_h, b_du_old_r, b_du_old_n = user_arrays(base_r, dual_90_10, old_targets_by_u)
    b_sh_rec_h, b_sh_rec_r, b_sh_rec_n = user_arrays(base_r, dual_shifted, recent_targets_by_u)
    b_sh_old_h, b_sh_old_r, b_sh_old_n = user_arrays(base_r, dual_shifted, old_targets_by_u)

    cfg_results = {}
    for cname, hl, fl in configs:
        rmap = recs_by_cfg[cname]
        p2 = evaluate_p2_full(catalog, eval_users, rmap, new_targets, is_new_item, item_counts_eval, total_nnz_eval)
        p23_res = None
        if post23_targets is not None and is_post23_item is not None:
            p23_h, p23_r, p23_s = [], [], []
            for u in eval_users:
                pt = post23_targets.get(u.user_idx)
                if pt:
                    rl = rmap[u.user_idx][:20]
                    p23_s.append(sum(1 for i in rl if is_post23_item[i]))
                    hh = len({catalog.idx_to_series[i] for i in rl} & pt)
                    p23_h.append(1.0 if hh > 0 else 0.0)
                    p23_r.append(hh / len(pt))
            p23_res = {
                "users_with_post2023_targets": len(p23_h),
                "post2023_hit20": round(float(np.mean(p23_h)), 6),
                "post2023_recall20": round(float(np.mean(p23_r)), 6),
                "mean_post2023_surfaced": round(float(np.mean(p23_s)), 4),
            }
        ov_h, ov_r, ov_n = user_arrays(rmap)
        du_h, du_r, du_n = user_arrays(rmap, dual_90_10)
        sh_h, sh_r, sh_n = user_arrays(rmap, dual_shifted)
        st_h, st_r, st_n = user_arrays(rmap, dual_stable)
        nd_h, nd_r, nd_n = user_arrays(rmap, non_dual_active)
        du_rec_h, du_rec_r, du_rec_n = user_arrays(rmap, dual_90_10, recent_targets_by_u)
        du_old_h, du_old_r, du_old_n = user_arrays(rmap, dual_90_10, old_targets_by_u)
        sh_rec_h, sh_rec_r, sh_rec_n = user_arrays(rmap, dual_shifted, recent_targets_by_u)
        sh_old_h, sh_old_r, sh_old_n = user_arrays(rmap, dual_shifted, old_targets_by_u)

        wish_leaks = sum(1 for u in eval_users if ({i for i, st, _ in u.history if st == 1} & set(rmap[u.user_idx])))
        full20_count = sum(1 for u in eval_users if len(rmap[u.user_idx]) == 20)
        ov20 = float(np.mean([len(set(rmap[u.user_idx][:20]) & set(base_r[u.user_idx][:20])) for u in eval_users]))

        ov_n_delta = _bootstrap_ci_delta(b_ov_n, ov_n)
        du_n_delta = _bootstrap_ci_delta(b_du_n, du_n)
        st_n_delta = _bootstrap_ci_delta(b_st_n, st_n)
        du_old_n_delta = _bootstrap_ci_delta(b_du_old_n, du_old_n)
        sh_rec_h_delta = _bootstrap_ci_delta(b_sh_rec_h, sh_rec_h)

        invs = p2["overall"]["invariants"]
        cfg_results[cname] = {
            "half_life_years": hl,
            "floor": fl,
            "overall": p2["overall"],
            "unseen_foldin": p2["by_split"]["unseen_foldin"],
            "by_cohort": p2["by_cohort"],
            "untrained_new_items": p2["untrained_new_items"],
            "post2023_era_anime": p23_res,
            "subgroups": {
                "dual_time_all": {"n": len(du_h), "hit20": round(float(du_h.mean()), 6), "recall20": round(float(du_r.mean()), 6), "ndcg20": round(float(du_n.mean()), 6)},
                "dual_shifted": {"n": len(sh_h), "hit20": round(float(sh_h.mean()), 6), "recall20": round(float(sh_r.mean()), 6), "ndcg20": round(float(sh_n.mean()), 6)},
                "dual_stable": {"n": len(st_h), "hit20": round(float(st_h.mean()), 6), "recall20": round(float(st_r.mean()), 6), "ndcg20": round(float(st_n.mean()), 6)},
                "non_dual_active": {"n": len(nd_h), "hit20": round(float(nd_h.mean()), 6), "recall20": round(float(nd_r.mean()), 6), "ndcg20": round(float(nd_n.mean()), 6)},
                "dual_all_recent_aligned": {"n": len(du_rec_h), "hit20": round(float(du_rec_h.mean()), 6), "recall20": round(float(du_rec_r.mean()), 6), "ndcg20": round(float(du_rec_n.mean()), 6)},
                "dual_all_old_aligned": {"n": len(du_old_h), "hit20": round(float(du_old_h.mean()), 6), "recall20": round(float(du_old_r.mean()), 6), "ndcg20": round(float(du_old_n.mean()), 6)},
                "dual_shifted_recent_aligned": {"n": len(sh_rec_h), "hit20": round(float(sh_rec_h.mean()), 6), "recall20": round(float(sh_rec_r.mean()), 6), "ndcg20": round(float(sh_rec_n.mean()), 6)},
                "dual_shifted_old_aligned": {"n": len(sh_old_h), "hit20": round(float(sh_old_h.mean()), 6), "recall20": round(float(sh_old_r.mean()), 6), "ndcg20": round(float(sh_old_n.mean()), 6)},
            },
            "deltas_vs_baseline": {
                "overall_hit20": _bootstrap_ci_delta(b_ov_h, ov_h),
                "overall_ndcg20": ov_n_delta,
                "dual_all_hit20": _bootstrap_ci_delta(b_du_h, du_h),
                "dual_all_ndcg20": du_n_delta,
                "dual_all_recent_hit20": _bootstrap_ci_delta(b_du_rec_h, du_rec_h),
                "dual_all_old_ndcg20": du_old_n_delta,
                "dual_shifted_hit20": _bootstrap_ci_delta(b_sh_h, sh_h),
                "dual_shifted_ndcg20": _bootstrap_ci_delta(b_sh_n, sh_n),
                "dual_shifted_recent_hit20": sh_rec_h_delta,
                "dual_shifted_old_ndcg20": _bootstrap_ci_delta(b_sh_old_n, sh_old_n),
                "dual_stable_ndcg20": st_n_delta,
                "non_dual_active_ndcg20": _bootstrap_ci_delta(b_nd_n, nd_n),
            },
            "full20_count": full20_count,
            "full20_rate": round(full20_count / max(1, len(eval_users)), 6),
            "top20_overlap_vs_baseline": round(ov20, 4),
            "wish_leaks": wish_leaks,
            "invariants_zero": (
                invs["nsfw"] == 0
                and invs["duplicate_series"] == 0
                and invs["entered_series_leak"] == 0
                and wish_leaks == 0
            ),
        }
        ov = p2["overall"]
        print(
            f"  [{cname:18s}] N20={ov['ndcg20']:.6f} ({ov_n_delta['rel_pct']:+.2f}%) H20={ov['hit20']:.4f} "
            f"| dualN20={du_n.mean():.4f} ({du_n_delta['rel_pct']:+.2f}%) "
            f"shRecH={sh_rec_h.mean():.4f} ({sh_rec_h_delta['rel_pct']:+.2f}%) "
            f"stN20={st_n.mean():.4f} ({st_n_delta['rel_pct']:+.2f}%) "
            f"duOldN={du_old_n.mean():.4f} ({du_old_n_delta['rel_pct']:+.2f}%) "
            f"| NewH={p2['untrained_new_items']['new_hit20']:.4f} NicheR={ov['long_tail_recall20']:.4f} "
            f"Cov={ov['catalog_coverage20']:.4f} ILD={ov['ild_semantic20']:.4f} "
            f"| full20={full20_count}/{len(eval_users)} inv_zero={cfg_results[cname]['invariants_zero']}"
        )

    return {
        "track": track_name,
        "model_version": engine.manifest.get("model_version"),
        "dataset_version": engine.manifest.get("dataset_version"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "cohort_counts": {
            "total": len(eval_users),
            "unseen_foldin": sum(1 for u in eval_users if u.is_unseen),
            "dual_90_10": len(dual_90_10),
            "dual_shifted": len(dual_shifted),
            "dual_shifted_cos_cutoff": round(p35, 4),
            "dual_stable": len(dual_stable),
            "dual_stable_cos_cutoff": round(p65, 4),
            "non_dual_active": len(non_dual_active),
        },
        "configs": cfg_results,
    }


def _legacy_score_edlae_one(engine: Core30ServingEngine, history, positive_vector=None):
    """Exact pre-vectorization ed_res Python loop for apples-to-apples latency comparison."""
    neg_pen = float(engine.cfg.get("edlae_neg_penalty", 0.20))
    idxs, w = positive_vector if positive_vector is not None else build_user_vector(engine.n_items, history, mode="weighted")
    neg_idx = build_negative_indices(history, engine.n_items) if neg_pen > 0 else np.empty(0, dtype=np.int32)
    z = np.zeros(engine.ed_lr_U.shape[1], dtype=np.float32)
    if len(idxs) > 0:
        a_pos = engine.ed_g2a[idxs]
        m_pos = a_pos >= 0
        if np.any(m_pos):
            z += w[m_pos] @ engine.ed_lr_U[a_pos[m_pos]]
    if len(neg_idx) > 0:
        a_neg = engine.ed_g2a[neg_idx]
        m_neg = a_neg >= 0
        if np.any(m_neg):
            z -= neg_pen * engine.ed_lr_U[a_neg[m_neg]].sum(axis=0)
    warm_sc = np.zeros(engine.n_items, dtype=np.float32)
    if np.any(z != 0):
        warm_sc[engine.ed_active] = z @ engine.ed_lr_V
    if len(idxs) > 0:
        indptr, indices, data = engine.ed_res.indptr, engine.ed_res.indices, engine.ed_res.data
        for g_i, w_i in zip(idxs, w):
            s, e = indptr[g_i], indptr[g_i + 1]
            if e > s:
                warm_sc[indices[s:e]] += w_i * data[s:e]
    bridge_sc = (engine.ed_V_bridge @ z).astype(np.float32)
    return warm_sc, bridge_sc, z


def _benchmark_latency(
    catalog: Catalog,
    pack_dir: Path,
    eval_users: List[EvalUser],
    is_new_item: np.ndarray,
    is_niche_item: np.ndarray,
    exists_mask: np.ndarray,
) -> dict:
    """Measure end-to-end pure-CPU serving latency (incl. real Core23Engine profile + score_all) at 1 & 4 threads."""
    c23_real = Core23Engine(catalog)
    eng = Core30ServingEngine(pack_dir, catalog, core23_engine=c23_real, verify_sha=True, allow_async_catalog=False)

    dual_users = [u for u in eval_users if _dual_gate_info(u.history, u.history_timestamps, float(u.eval_now_ts), 90, 3.0, 10, 10)[0]]
    rng = np.random.default_rng(42)
    strat_idx = rng.choice(len(eval_users), size=min(200, len(eval_users)), replace=False)
    strat_users = [eval_users[int(i)] for i in strat_idx]

    # Warmup
    for u in strat_users[:5]:
        eng.recommend_one(
            u.history, top_k=20, algorithm="pareto", budget=500,
            is_new_item=is_new_item, is_niche_item=is_niche_item, exists_mask=exists_mask,
            timestamps=u.history_timestamps, now_ts=u.eval_now_ts,
        )

    def run_set(users: List[EvalUser], hl: float, legacy_ed_res: bool, threads: int) -> dict:
        orig_hl = eng.cfg["inference_recency_half_life_years"]
        orig_ed = eng.score_edlae_one
        eng.cfg["inference_recency_half_life_years"] = hl
        if legacy_ed_res:
            eng.score_edlae_one = lambda h, positive_vector=None: _legacy_score_edlae_one(eng, h, positive_vector=positive_vector)
        try:
            def one(u: EvalUser) -> float:
                _, info = eng.recommend_one(
                    u.history, top_k=20, algorithm="pareto", budget=500,
                    is_new_item=is_new_item, is_niche_item=is_niche_item, exists_mask=exists_mask,
                    timestamps=u.history_timestamps, now_ts=u.eval_now_ts,
                )
                return float(info["latency_ms"])

            if threads <= 1:
                lats = [one(u) for u in users]
            else:
                with ThreadPoolExecutor(max_workers=threads) as ex:
                    lats = list(ex.map(one, users))
            return _pcts(lats)
        finally:
            eng.cfg["inference_recency_half_life_years"] = orig_hl
            eng.score_edlae_one = orig_ed

    # Verify numerical equivalence of legacy loop vs shipped vectorized ed_res
    max_diff = 0.0
    for u in dual_users[:20]:
        pv = build_user_vector(catalog.n_items, u.history, mode="weighted")
        wl, bl, _ = _legacy_score_edlae_one(eng, u.history, positive_vector=pv)
        wv, bv, _ = eng.score_edlae_one(u.history, positive_vector=pv)
        max_diff = max(max_diff, float(np.max(np.abs(wl - wv))), float(np.max(np.abs(bl - bv))))

    # Verify 6/6 SAMPLE_PERSONAS undated neutrality on real engine
    persona_neutral = {}
    orig_hl = eng.cfg["inference_recency_half_life_years"]
    for p in SAMPLE_PERSONAS:
        hp = [
            (catalog.id_to_idx[int(c["subjectId"])], int(c.get("status", 2)), float(c.get("rating", 0)))
            for c in p["collections"] if int(c["subjectId"]) in catalog.id_to_idx
        ]
        eng.cfg["inference_recency_half_life_years"] = 0.0
        r0, _ = eng.recommend_one(hp, top_k=20, algorithm="pareto", budget=500, timestamps=[0.0] * len(hp), now_ts=float(eval_users[0].eval_now_ts))
        eng.cfg["inference_recency_half_life_years"] = 1.0
        r1, _ = eng.recommend_one(hp, top_k=20, algorithm="pareto", budget=500, timestamps=[0.0] * len(hp), now_ts=float(eval_users[0].eval_now_ts))
        persona_neutral[p["id"]] = (r0 == r1)
    eng.cfg["inference_recency_half_life_years"] = orig_hl

    print(f"\n=== End-to-End CPU Latency (real Core23Engine CSR + B=500 + Pareto) | ed_res max_abs_diff={max_diff:.2e} ===")
    res = {
        "ed_res_loop_vs_vec_max_abs_diff": float(max_diff),
        "sample_personas_undated_neutrality": persona_neutral,
        "all_personas_neutral": all(persona_neutral.values()),
        "stratified_200_1thread": {
            "legacy_unvec_hl0": run_set(strat_users, 0.0, True, 1),
            "shipped_vec_hl1y_f50": run_set(strat_users, 1.0, False, 1),
        },
        "dual_time_1thread": {
            "legacy_unvec_hl0": run_set(dual_users, 0.0, True, 1),
            "shipped_vec_hl1y_f50": run_set(dual_users, 1.0, False, 1),
        },
        "dual_time_4threads": {
            "legacy_unvec_hl0": run_set(dual_users, 0.0, True, 4),
            "shipped_vec_hl1y_f50": run_set(dual_users, 1.0, False, 4),
        },
    }
    for group in ("stratified_200_1thread", "dual_time_1thread", "dual_time_4threads"):
        a = res[group]["legacy_unvec_hl0"]
        b = res[group]["shipped_vec_hl1y_f50"]
        print(f"  [{group:24s}] legacy p50={a['p50_ms']}ms p95={a['p95_ms']}ms | shipped p50={b['p50_ms']}ms p95={b['p95_ms']}ms p99={b['p99_ms']}ms")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible evaluation for soft relative recency & CPU serving latency.")
    default_work = Path(os.environ.get("FANJI_REC_WORK_DIR", str(REPO_ROOT.parent / "research" / "_rec_v3_work")))
    parser.add_argument("--work-dir", type=Path, default=default_work)
    parser.add_argument("--catalog-dir", type=Path, default=None)
    parser.add_argument("--packs-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "research" / "results" / "recency_202612" / "eval_recency_202612.json")
    parser.add_argument("--half-life-years", type=float, default=1.0)
    parser.add_argument("--floor", type=float, default=0.50)
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    catalog_dir = (args.catalog_dir or (work_dir / "raw" / "snapshot")).resolve()
    packs_dir = (args.packs_dir or (work_dir / "frozen_packs")).resolve()
    shards_dir = work_dir / "fresh_v0" / "shards"
    p2_dir = work_dir / "dataset_p2_temporal"

    fresh_pack = packs_dir / "core30_fresh2026_fp16"
    mixed_pack = packs_dir / "core30_mixed2026_fp16"
    tcut22_pack = packs_dir / "core30_tcut2022_fp16"

    print(f"Loading frozen catalog from {catalog_dir} ...")
    catalog = Catalog.load(catalog_dir)

    print("Building Track B 2026-H2 evaluation split...")
    (eval_b, unew_b, is_unew_b, is_niche_b, exists_b, icnt_b, nnz_b, core23_b, c23_sc_b, c23_prof_b, p23_b, is_p23_b, t_cut_str) = _build_track_b(catalog, shards_dir)

    eng_fresh = Core30ServingEngine(fresh_pack, catalog, core23_engine=core23_b, verify_sha=True, allow_async_catalog=False)
    res_b_fresh = _evaluate_track_with_production_engine(
        f"Track B Fresh 2026 (T_cut={t_cut_str})", catalog, eng_fresh, eval_b, unew_b, is_unew_b, is_niche_b,
        exists_b, icnt_b, nnz_b, c23_sc_b, c23_prof_b, args.half_life_years, args.floor,
        post23_targets=p23_b, is_post23_item=is_p23_b,
    )
    del eng_fresh

    eng_mixed = Core30ServingEngine(mixed_pack, catalog, core23_engine=core23_b, verify_sha=True, allow_async_catalog=False)
    res_b_mixed = _evaluate_track_with_production_engine(
        f"Track B Mixed 2026 (T_cut={t_cut_str})", catalog, eng_mixed, eval_b, unew_b, is_unew_b, is_niche_b,
        exists_b, icnt_b, nnz_b, c23_sc_b, c23_prof_b, args.half_life_years, args.floor,
        post23_targets=p23_b, is_post23_item=is_p23_b,
    )
    del eng_mixed

    print("\nLoading Track A Bangumi15M 2022-07 evaluation split...")
    train_b = sp.load_npz(p2_dir / "train_ui_binary.npz").tocsr()
    meta_npz = np.load(p2_dir / "tcut_metadata.npz")
    is_new_all = meta_npz["is_new_item"].astype(bool)
    tcut_bayes_q = meta_npz["tcut_bayes_quality"].astype(np.float32)
    tcut_votes = meta_npz["tcut_votes"].astype(np.int32)
    hist_votes_2023 = meta_npz["hist_votes_2023"].astype(np.int32)
    exists_2023 = np.array([(not s.nsfw) and ((not s.date) or (s.date <= TEST_END_2023)) for s in catalog.subjects], dtype=bool)
    is_new_2023 = is_new_all & exists_2023
    icnt_2023 = np.diff(train_b.tocsc().indptr).astype(np.int32)
    tail_p80_23 = int(np.percentile(icnt_2023[icnt_2023 > 0], 80))
    is_niche_2023 = exists_2023 & (~is_new_2023) & (icnt_2023 > 0) & (icnt_2023 <= tail_p80_23) & (hist_votes_2023 < 2000)
    with (p2_dir / "eval_test.pkl").open("rb") as f:
        tpkg = pickle.load(f)
    eval_a: List[EvalUser] = tpkg["users"]
    new_a: Dict[int, Set[str]] = tpkg["new_item_targets"]
    core23_a = Core23ProdBudgetEngine(catalog, tcut_bayes_q, tcut_votes)
    c23_prof_a, c23_sc_a = {}, {}
    for u in eval_a:
        p = core23_a.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        c23_prof_a[u.user_idx] = p
        c23_sc_a[u.user_idx] = core23_a.score_all_tcut(p, seed=SEED)

    eng_a = Core30ServingEngine(tcut22_pack, catalog, core23_engine=core23_a, verify_sha=True, allow_async_catalog=False)
    res_a = _evaluate_track_with_production_engine(
        "Track A Bangumi15M (T_cut=2022-07-01)", catalog, eng_a, eval_a, new_a, is_new_2023, is_niche_2023,
        exists_2023, icnt_2023, int(train_b.nnz), c23_sc_a, c23_prof_a, args.half_life_years, args.floor,
    )
    del eng_a

    latency = _benchmark_latency(catalog, fresh_pack, eval_b, is_unew_b, is_niche_b, exists_b)

    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": _git_head(),
        "command": " ".join(sys.argv),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", ""),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
        },
        "config": {
            "half_life_years": args.half_life_years,
            "floor": args.floor,
            "algorithm": "pareto",
            "top_k": 20,
            "budget": 500,
        },
        "inputs": {
            "catalog_vector_version": int(catalog.vector_version),
            "catalog_base_sha256": str(catalog.base_sha256),
            "catalog_n_items": int(catalog.n_items),
            "pack_manifest_sha256": {
                "fresh2026": _sha256_file(fresh_pack / "pack_manifest.json"),
                "mixed2026": _sha256_file(mixed_pack / "pack_manifest.json"),
                "tcut2022": _sha256_file(tcut22_pack / "pack_manifest.json"),
            },
        },
        "tracks": {
            "track_b_fresh2026": res_b_fresh,
            "track_b_mixed2026": res_b_mixed,
            "track_a_tcut2022": res_a,
        },
        "latency_and_neutrality": latency,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved reproducible evaluation JSON to {args.out_json}")


if __name__ == "__main__":
    main()
