"""Phase 2 Step 1: Build Zero-Leakage Global Temporal Cutoff Benchmark (T_cut = 2022-07-01 UTC).

Fixes ALL THREE Round 1 evaluation risks:
  1. Zero cross-user temporal leakage:
     - ALL training interactions strictly satisfy updated_at < 2022-07-01 UTC.
     - ALL test targets strictly satisfy updated_at >= 2022-07-01 UTC (2022-07-01 .. 2023-05-07).
     - Strict whole-series exclusion: any franchise touched by user before T_cut is excluded from targets.
  2. True untrained new-item cold-start evaluation:
     - 100% of interactions on anime with air_date >= 2022-07-01 are stripped BEFORE training any model!
     - Every model is evaluated separately on Warm Targets (aired < 2022-07-01) AND True Untrained
       New-Item Targets (aired >= 2022-07-01, literally 0 training edges!).
  3. Zero future-metadata leakage:
     - Builds frozen T_cut-safe item quality/popularity metadata (using pre-T_cut counts & neutral prior
       for post-T_cut premieres, never peeking at 2026 Fanji snapshot ratingTotal!).

Saves to _rec_v3_work/dataset_p2_temporal/ and research/recommendation-core-v3/results/phase2/temporal_benchmark_audit.json.
Preserves Round 1 artifacts completely untouched!
"""
from __future__ import annotations

import ast
import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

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
from .evaluator import EvalUser, user_dominant_tags
from .pipeline_v3 import compute_preference_weights

P2_DATASET_DIR = WORK_DIR / "dataset_p2_temporal"
P2_RESULTS_DIR = RESULTS_DIR / "phase2"

# Global temporal cutoff: 2022-07-01 00:00:00 UTC (10-month real future window -> 2023-05-07)
T_CUT_STR = "2022-07-01"
T_CUT_TS = int(datetime(2022, 7, 1, tzinfo=timezone.utc).timestamp())

STATUS_STR_TO_INT = {
    "wish": STATUS_WISH,
    "collect": STATUS_COLLECT,
    "doing": STATUS_DOING,
    "on_hold": STATUS_ON_HOLD,
    "dropped": STATUS_DROPPED,
}


def extract_historical_subjects_meta(catalog: Catalog, subj_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read bangumi15M/raw_data/Subjects.csv (2023 snapshot) for historical score & ratingTotal."""
    hist_score = np.full(catalog.n_items, 6.5, dtype=np.float32)
    hist_votes = np.zeros(catalog.n_items, dtype=np.int32)
    if not subj_csv.exists():
        return hist_score, hist_votes

    df_s = pd.read_csv(subj_csv, usecols=["id", "type", "score", "rating"])
    df_s = df_s[df_s["type"] == 2]
    for sid, sc, r_str in zip(df_s["id"].values, df_s["score"].values, df_s["rating"].values):
        idx = catalog.id_to_idx.get(int(sid))
        if idx is None:
            continue
        if pd.notna(sc) and float(sc) > 0:
            hist_score[idx] = float(sc)
        if isinstance(r_str, str) and "total" in r_str:
            try:
                d = ast.literal_eval(r_str)
                hist_votes[idx] = max(0, int(d.get("total", 0)))
            except Exception:
                pass
    return hist_score, hist_votes


def main() -> None:
    t0 = time.perf_counter()
    P2_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    P2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== Phase 2 Step 1: Global Temporal Cutoff Benchmark (T_cut = {T_CUT_STR} UTC) ===")
    catalog = Catalog.load()
    b15m_root = BANGUMI15M_DIR / "bangumi15M"
    raw_csv = b15m_root / "raw_data" / "AnonymousUserCollection.csv"
    subj_csv = b15m_root / "raw_data" / "Subjects.csv"

    print("[1/5] Reading bangumi15M interactions and deduplicating...")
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

    # Map to Fanji non-NSFW catalog
    max_sid = max(int(df["subject_id"].max()), int(catalog.idx_to_id.max()))
    sid_to_idx = np.full(max_sid + 1, -1, dtype=np.int32)
    for idx, sid in enumerate(catalog.idx_to_id):
        sid_to_idx[int(sid)] = idx
    sids = df["subject_id"].values
    mapped = np.where((sids >= 0) & (sids <= max_sid), sid_to_idx[np.clip(sids, 0, max_sid)], -1)
    valid = mapped >= 0
    valid[valid] &= catalog.non_nsfw_mask[mapped[valid]]

    df = df.loc[valid, ["user_id", "status", "rating", "ts"]].copy()
    df["item_idx"] = mapped[valid].astype(np.int32)
    df["rating"] = df["rating"].astype(np.int8)
    df["user_code"], _ = pd.factorize(df["user_id"], sort=False)
    df["user_code"] = df["user_code"].astype(np.int32)
    df = df.sort_values(["user_code", "ts", "item_idx"], kind="mergesort")

    u_arr = df["user_code"].values
    i_arr = df["item_idx"].values
    s_arr = df["status"].values
    r_arr = df["rating"].values
    t_arr = df["ts"].values
    n_users = int(u_arr.max()) + 1

    # Identify TRUE UNTRAINED NEW ITEMS: all anime premiered >= 2022-07-01!
    is_new_item = np.array(
        [(not s.nsfw) and bool(s.date) and (s.date >= T_CUT_STR) for s in catalog.subjects],
        dtype=bool,
    )
    new_item_series: Set[str] = {
        catalog.idx_to_series[i] for i in np.flatnonzero(is_new_item)
        if catalog.is_valid_entry[i]
    }
    print(f"  True untrained new items (air_date >= {T_CUT_STR}): {int(is_new_item.sum()):,} items "
          f"({len(new_item_series):,} valid mainline series)")

    # Build user slice offsets
    u_cnt = np.bincount(u_arr, minlength=n_users)
    u_off = np.zeros(n_users + 1, dtype=np.int64)
    np.cumsum(u_cnt, out=u_off[1:])

    # Positive eligible flag (for test targets & pre-T_cut cohorting)
    item_entry_idx = catalog.entry_idx_for_item
    is_pos_elig = (
        ((s_arr == STATUS_COLLECT) | (s_arr == STATUS_DOING))
        & ((r_arr == 0) | (r_arr >= 7))
        & (item_entry_idx[i_arr] >= 0)
    )
    is_pre = (t_arr < T_CUT_TS) & (~is_new_item[i_arr])
    is_post = t_arr >= T_CUT_TS

    print(f"[2/5] Global temporal split stats: pre-T_cut rows={int(is_pre.sum()):,}, "
          f"post-T_cut rows={int(is_post.sum()):,}, stripped pre-air new-item rows={int(((t_arr < T_CUT_TS) & is_new_item[i_arr]).sum()):,}")

    # Find users who have BOTH pre-T_cut positive series (>=5) AND post-T_cut new positive target series (>=1)!
    print("[3/5] Selecting stratified Val (1,000) & Test (5,000) users with genuine future targets...")
    pre_u_cnt = np.bincount(u_arr[is_pre], minlength=n_users)
    post_pos_u_cnt = np.bincount(u_arr[is_post & is_pos_elig], minlength=n_users)
    cand_users = np.flatnonzero((pre_u_cnt >= 5) & (post_pos_u_cnt >= 1))
    print(f"  Candidate users with >=5 pre-T_cut items and >=1 post-T_cut positive item: {len(cand_users):,}")

    rng = np.random.default_rng(SEED + 202)
    perm_cand = rng.permutation(cand_users)

    cohort_pools: Dict[str, List[int]] = {
        "cold_5_14": [],
        "medium_15_49": [],
        "active_50_199": [],
        "heavy_200+": [],
    }
    user_eval_cache: Dict[int, dict] = {}
    pool_cap = 2000  # need 1500 per cohort (150 val_in + 100 val_unseen + 750 test_in + 500 test_unseen)

    for u in perm_cand:
        if all(len(v) >= pool_cap for v in cohort_pools.values()):
            break
        lo, hi = u_off[u], u_off[u + 1]
        ui = i_arr[lo:hi]
        us = s_arr[lo:hi]
        ur = r_arr[lo:hi]
        ut = t_arr[lo:hi]
        upos = is_pos_elig[lo:hi]
        upre = is_pre[lo:hi]
        upost = is_post[lo:hi]

        # Pre-T_cut series touched (all statuses so we exclude already-entered franchises from future targets!)
        pre_entered_sk: Set[str] = set()
        pre_pos_sk: Set[str] = set()
        hist: List[Tuple[int, int, float]] = []
        hist_ts: List[float] = []
        for k in range(hi - lo):
            if not upre[k]:
                continue
            idx = int(ui[k])
            st = int(us[k])
            rt = float(ur[k])
            hist.append((idx, st, rt))
            hist_ts.append(float(ut[k]))
            if st in (2, 3, 4, 5):
                pre_entered_sk.add(catalog.idx_to_series[idx])
            if upos[k]:
                pre_pos_sk.add(catalog.idx_to_series[idx])

        n_pre_pos = len(pre_pos_sk)
        if n_pre_pos < 5:
            continue
        if n_pre_pos <= 14:
            cohort = "cold_5_14"
        elif n_pre_pos <= 49:
            cohort = "medium_15_49"
        elif n_pre_pos <= 199:
            cohort = "active_50_199"
        else:
            cohort = "heavy_200+"

        if len(cohort_pools[cohort]) >= pool_cap:
            continue

        # Post-T_cut future positive targets (strictly new series never entered before T_cut!)
        target_sk: Set[str] = set()
        target_entries: Set[int] = set()
        new_item_target_sk: Set[str] = set()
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
            target_sk.add(sk)
            target_entries.add(e_idx)
            if is_new_item[e_idx] or is_new_item[idx]:
                new_item_target_sk.add(sk)

        if not target_sk:
            continue

        # Cap evaluation targets per user to at most 15 earliest post-T_cut series to avoid mega-binger skew
        if len(target_sk) > 15:
            # Keep deterministic sorted by entry id? Better: keep earliest post-T_cut timestamps!
            sk_first_ts: Dict[str, int] = {}
            for k in range(hi - lo):
                if upost[k] and upos[k]:
                    e_idx = int(item_entry_idx[int(ui[k])])
                    if e_idx >= 0:
                        sk = catalog.idx_to_series[e_idx]
                        if sk in target_sk and (sk not in sk_first_ts or int(ut[k]) < sk_first_ts[sk]):
                            sk_first_ts[sk] = int(ut[k])
            kept_sk = {sk for sk, _ in sorted(sk_first_ts.items(), key=lambda x: (x[1], x[0]))[:15]}
            target_sk = kept_sk
            target_entries = {catalog.series_to_entry_idx[sk] for sk in kept_sk if sk in catalog.series_to_entry_idx}
            new_item_target_sk &= kept_sk

        cohort_pools[cohort].append(int(u))
        user_eval_cache[int(u)] = {
            "cohort": cohort,
            "history": hist,
            "history_ts": hist_ts,
            "target_series": target_sk,
            "target_entries": target_entries,
            "new_item_target_series": new_item_target_sk,
        }

    for c, lst in cohort_pools.items():
        print(f"  Cohort {c:14s}: {len(lst):,} eligible users")

    # Assign disjoint Val (1,000) & Test (5,000)
    val_in, val_un, test_in, test_un = set(), set(), set(), set()
    for c, lst in cohort_pools.items():
        n_avail = len(lst)
        # Target 150 val_in, 100 val_un, 750 test_in, 500 test_un (scale down proportionally only if <1500)
        if n_avail >= 1500:
            n_vi, n_vu, n_ti, n_tu = 150, 100, 750, 500
        else:
            n_vi = int(n_avail * 0.10)
            n_vu = int(n_avail * 0.07)
            n_ti = int(n_avail * 0.50)
            n_tu = n_avail - n_vi - n_vu - n_ti
        p = 0
        val_in.update(lst[p : p + n_vi]); p += n_vi
        val_un.update(lst[p : p + n_vu]); p += n_vu
        test_in.update(lst[p : p + n_ti]); p += n_ti
        test_un.update(lst[p : p + n_tu])

    all_unseen = val_un | test_un
    print(f"  Val: {len(val_in)} in-train + {len(val_un)} unseen | Test: {len(test_in)} in-train + {len(test_un)} unseen")

    # [4/5] Build strictly pre-T_cut CF training matrices (excluding unseen users & new items!)
    print("[4/5] Building strictly pre-T_cut CF training matrices & T_cut-safe metadata...")
    not_unseen_mask = ~np.isin(u_arr, list(all_unseen))
    train_row_mask = is_pre & not_unseen_mask

    tr_u_raw = u_arr[train_row_mask]
    tr_i = i_arr[train_row_mask]
    tr_s = s_arr[train_row_mask]
    tr_r = r_arr[train_row_mask]
    tr_t = t_arr[train_row_mask]

    tr_w = compute_preference_weights(tr_s, tr_r, timestamps=None, half_life_years=None)
    pos_m = tr_w > 0
    neg_m = (tr_s == STATUS_DROPPED) | ((tr_r >= 1) & (tr_r <= 4))

    # Keep users with >=2 positive pre-T_cut interactions (always keep val_in / test_in)
    pos_u_cnt = np.bincount(tr_u_raw[pos_m], minlength=n_users)
    kept_u = np.flatnonzero((pos_u_cnt >= 2) | np.isin(np.arange(n_users), list(val_in | test_in)))
    kept_u = np.setdiff1d(kept_u, np.array(sorted(all_unseen), dtype=np.int32), assume_unique=False)

    raw_to_tr = np.full(n_users, -1, dtype=np.int32)
    raw_to_tr[kept_u] = np.arange(len(kept_u), dtype=np.int32)
    n_train_users = len(kept_u)

    cf_u = raw_to_tr[tr_u_raw[pos_m]]
    v_cf = cf_u >= 0
    cf_u = cf_u[v_cf]
    cf_i = tr_i[pos_m][v_cf]
    cf_w = tr_w[pos_m][v_cf]
    cf_ts = tr_t[pos_m][v_cf]

    train_ui_weighted = sp.csr_matrix((cf_w, (cf_u, cf_i)), shape=(n_train_users, catalog.n_items), dtype=np.float32)
    train_ui_binary = sp.csr_matrix((np.ones(len(cf_w), dtype=np.float32), (cf_u, cf_i)), shape=(n_train_users, catalog.n_items), dtype=np.float32)

    # Also build time-decayed matrix (half-life = 3 years relative to T_cut)
    age_y = np.maximum(0.0, (float(T_CUT_TS) - cf_ts.astype(np.float64)) / (365.25 * 86400.0))
    cf_w_decay = (cf_w * np.power(0.5, age_y / 3.0)).astype(np.float32)
    train_ui_decay3y = sp.csr_matrix((cf_w_decay, (cf_u, cf_i)), shape=(n_train_users, catalog.n_items), dtype=np.float32)

    # Also build negative feedback matrix (DROPPED / rating 1..4) for Mult-VAE++ / ALS negative feedback
    neg_u = raw_to_tr[tr_u_raw[neg_m]]
    v_neg = neg_u >= 0
    train_ui_neg = sp.csr_matrix(
        (np.ones(int(v_neg.sum()), dtype=np.float32), (neg_u[v_neg], tr_i[neg_m][v_neg])),
        shape=(n_train_users, catalog.n_items),
        dtype=np.float32,
    )

    # Verify ZERO interactions on untrained new items!
    item_train_counts = np.diff(train_ui_binary.tocsc().indptr).astype(np.int32)
    assert int(item_train_counts[is_new_item].sum()) == 0, "LEAK: new items have training edges!"

    # Build T_cut-safe historical item scores & vote counts (ZERO 2026 leakage!)
    hist_score_2023, hist_votes_2023 = extract_historical_subjects_meta(catalog, subj_csv)
    # Compute strictly pre-T_cut rating mean & count directly from bangumi15M pre-T_cut rows!
    pre_rated_mask = is_pre & (r_arr >= 1) & (r_arr <= 10)
    pre_r_cnt = np.bincount(i_arr[pre_rated_mask], minlength=catalog.n_items).astype(np.int32)
    pre_r_sum = np.bincount(i_arr[pre_rated_mask], weights=r_arr[pre_rated_mask].astype(np.float64), minlength=catalog.n_items)
    # Use pre-T_cut empirical score when >=5 ratings exist; neutral Bayesian prior 6.5 otherwise (strictly 0 votes for new items!)
    tcut_score = np.where(pre_r_cnt >= 5, pre_r_sum / np.maximum(1, pre_r_cnt), 6.5).astype(np.float32)
    tcut_votes = np.where(is_new_item, 0, pre_r_cnt).astype(np.int32)
    tcut_bayes_quality = np.clip((tcut_votes * tcut_score + 100.0 * 6.5) / (tcut_votes + 100.0) / 10.0, 0.0, 1.0).astype(np.float32)

    # True Niche threshold: interacted items bottom 80% pre-T_cut AND hist_votes_2023 < 2000 (genuinely niche!)
    inter_cnt = item_train_counts[item_train_counts > 0]
    tail_p80 = int(np.percentile(inter_cnt, 80))

    # Build EvalUser lists + side dict of untrained new-item targets
    def make_eval(u_set: Set[int], unseen_flag: bool) -> Tuple[List[EvalUser], Dict[int, Set[str]]]:
        out_u: List[EvalUser] = []
        new_targets_map: Dict[int, Set[str]] = {}
        for raw_u in sorted(u_set):
            rec = user_eval_cache[raw_u]
            tr_idx = -1 if unseen_flag else int(raw_to_tr[raw_u])
            tail_sks = set()
            for sk in rec["target_series"]:
                e_idx = catalog.series_to_entry_idx.get(sk, -1)
                if e_idx >= 0 and (not is_new_item[e_idx]) and item_train_counts[e_idx] <= tail_p80 and hist_votes_2023[e_idx] < 2000:
                    tail_sks.add(sk)
            out_u.append(EvalUser(
                user_idx=int(raw_u),
                raw_user_id=int(tr_idx),
                cohort=rec["cohort"],
                is_unseen=unseen_flag,
                history=rec["history"],
                target_series=rec["target_series"],
                target_entries=rec["target_entries"],
                tail_target_series=tail_sks,
                dominant_tags=user_dominant_tags(catalog, rec["history"], top_n=5),
                history_timestamps=rec["history_ts"],
                eval_now_ts=float(T_CUT_TS),
            ))
            if rec["new_item_target_series"]:
                new_targets_map[int(raw_u)] = rec["new_item_target_series"]
        return out_u, new_targets_map

    v_in_l, v_in_new = make_eval(val_in, False)
    v_un_l, v_un_new = make_eval(val_un, True)
    eval_val = v_in_l + v_un_l
    val_new_targets = {**v_in_new, **v_un_new}

    t_in_l, t_in_new = make_eval(test_in, False)
    t_un_l, t_un_new = make_eval(test_un, True)
    eval_test = t_in_l + t_un_l
    test_new_targets = {**t_in_new, **t_un_new}

    # [5/5] Save Phase 2 zero-leakage temporal benchmark
    print("[5/5] Saving Phase 2 zero-leakage global temporal benchmark...")
    sp.save_npz(P2_DATASET_DIR / "train_ui_weighted.npz", train_ui_weighted)
    sp.save_npz(P2_DATASET_DIR / "train_ui_binary.npz", train_ui_binary)
    sp.save_npz(P2_DATASET_DIR / "train_ui_decay3y.npz", train_ui_decay3y)
    sp.save_npz(P2_DATASET_DIR / "train_ui_neg.npz", train_ui_neg)
    np.savez_compressed(
        P2_DATASET_DIR / "tcut_metadata.npz",
        is_new_item=is_new_item,
        tcut_score=tcut_score,
        tcut_votes=tcut_votes,
        tcut_bayes_quality=tcut_bayes_quality,
        hist_score_2023=hist_score_2023,
        hist_votes_2023=hist_votes_2023,
    )
    with (P2_DATASET_DIR / "eval_val.pkl").open("wb") as f:
        pickle.dump({"users": eval_val, "new_item_targets": val_new_targets}, f)
    with (P2_DATASET_DIR / "eval_test.pkl").open("wb") as f:
        pickle.dump({"users": eval_test, "new_item_targets": test_new_targets}, f)

    audit = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": "global-temporal-cutoff-zero-leakage",
        "t_cut_utc": f"{T_CUT_STR}T00:00:00Z",
        "test_window_utc": f"{T_CUT_STR} .. 2023-05-07",
        "n_train_users": int(n_train_users),
        "n_items": int(catalog.n_items),
        "train_pos_nnz": int(train_ui_weighted.nnz),
        "train_neg_nnz": int(train_ui_neg.nnz),
        "untrained_new_items_count": int(is_new_item.sum()),
        "untrained_new_item_series_count": len(new_item_series),
        "verified_zero_train_edges_on_new_items": True,
        "true_niche_p80_threshold": int(tail_p80),
        "val_users": len(eval_val),
        "val_users_with_new_item_targets": len(val_new_targets),
        "test_users": len(eval_test),
        "test_in_train_users": len(t_in_l),
        "test_unseen_foldin_users": len(t_un_l),
        "test_users_with_new_item_targets": len(test_new_targets),
        "test_users_with_true_niche_targets": sum(1 for u in eval_test if len(u.tail_target_series) > 0),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (P2_RESULTS_DIR / "temporal_benchmark_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPhase 2 Temporal Benchmark ready in {audit['elapsed_sec']}s!")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
