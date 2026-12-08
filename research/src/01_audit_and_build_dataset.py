"""Step 1: Audit external datasets (bangumi15m, Fanji snapshot, windrises) and build reusable local dataset.

Outputs:
  - research/recommendation-core-v3/results/data_audit.json
  - _rec_v3_work/dataset/
      train_ui_weighted.npz    (SciPy CSR: n_train_users x n_items, preference-weighted positive interactions)
      train_ui_binary.npz      (SciPy CSR: n_train_users x n_items, binary positive interactions)
      explicit_ratings.npz     (u, i, r int32/float32 arrays of explicit 1-10 ratings in training split)
      eval_val.pkl             (1,000 stratified validation EvalUsers: 600 in-train + 400 unseen fold-in)
      eval_test.pkl            (5,000 stratified test EvalUsers: 3,000 in-train + 2,000 unseen fold-in)
      cold_item_benchmark.pkl  (300 masked new-item series + affected test users for real new-item cold-start eval)
      dataset_meta.json        (counts, thresholds, user/item mappings metadata)
"""
from __future__ import annotations

import json
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .catalog import Catalog
from .config import (
    BANGUMI15M_DIR,
    BANGUMI15M_ZIP,
    DATASET_DIR,
    RESULTS_DIR,
    SEED,
    STATUS_COLLECT,
    STATUS_DOING,
    STATUS_DROPPED,
    STATUS_ON_HOLD,
    STATUS_WISH,
)
from .evaluator import EvalUser, user_dominant_tags
from .models.cf_neighborhood import build_user_vector

STATUS_STR_TO_INT = {
    "wish": STATUS_WISH,
    "collect": STATUS_COLLECT,
    "doing": STATUS_DOING,
    "on_hold": STATUS_ON_HOLD,
    "dropped": STATUS_DROPPED,
}


def compute_pref_weight(status: np.ndarray, rating: np.ndarray) -> np.ndarray:
    """Vectorized positive preference weight matching models/cf_neighborhood.build_user_vector."""
    w = np.zeros(len(status), dtype=np.float32)

    # WISH
    m_wish = status == STATUS_WISH
    w[m_wish] = 0.35

    # ON_HOLD (only if rating >= 7)
    m_hold = (status == STATUS_ON_HOLD) & (rating >= 7)
    w[m_hold] = 0.25

    # DOING (exclude low rating 1..4)
    m_doing_unrated = (status == STATUS_DOING) & (rating == 0)
    w[m_doing_unrated] = 0.75
    m_doing_rated = (status == STATUS_DOING) & (rating >= 5)
    w[m_doing_rated] = 0.75 * (0.4 + 0.1 * rating[m_doing_rated])

    # COLLECT (exclude low rating 1..4)
    m_col_unrated = (status == STATUS_COLLECT) & (rating == 0)
    w[m_col_unrated] = 0.85
    m_col_mid = (status == STATUS_COLLECT) & (rating >= 5) & (rating <= 6)
    w[m_col_mid] = 0.35
    w[(status == STATUS_COLLECT) & (rating == 7)] = 0.80
    w[(status == STATUS_COLLECT) & (rating == 8)] = 1.00
    w[(status == STATUS_COLLECT) & (rating == 9)] = 1.25
    w[(status == STATUS_COLLECT) & (rating == 10)] = 1.50
    return w


def audit_task1_split(catalog: Catalog, b15m_root: Path) -> dict:
    """Audit klion23/bangumi15m's original train_test_split_task1 for series leakage & cohort bias."""
    test_csv = b15m_root / "train_test_split_task1" / "AnonymousUserCollectionTest.csv"
    train_csv = b15m_root / "train_test_split_task1" / "AnonymousUserCollectionTrain.csv"
    if not test_csv.exists() or not train_csv.exists():
        return {"present": False}

    df_test = pd.read_csv(test_csv, usecols=["user_id", "subject_id", "rating", "type"])
    test_users = set(df_test["user_id"].unique())

    # Scan only rows of those 800 test users from train CSV in chunks
    user_train_series: Dict[str, Set[str]] = {u: set() for u in test_users}
    user_train_counts: Counter = Counter()
    for chunk in pd.read_csv(train_csv, usecols=["user_id", "subject_id"], chunksize=1_000_000):
        sub = chunk[chunk["user_id"].isin(test_users)]
        for uid, sid in zip(sub["user_id"].values, sub["subject_id"].values):
            user_train_counts[uid] += 1
            idx = catalog.id_to_idx.get(int(sid))
            if idx is not None:
                user_train_series[uid].add(catalog.idx_to_series[idx])

    mapped_test = 0
    leaked_series_rows = 0
    leaked_users = set()
    for uid, sid in zip(df_test["user_id"].values, df_test["subject_id"].values):
        idx = catalog.id_to_idx.get(int(sid))
        if idx is None:
            continue
        mapped_test += 1
        if catalog.idx_to_series[idx] in user_train_series[uid]:
            leaked_series_rows += 1
            leaked_users.add(uid)

    cnts = list(user_train_counts.values())
    return {
        "present": True,
        "test_rows": int(len(df_test)),
        "test_users": int(len(test_users)),
        "mapped_test_rows": int(mapped_test),
        "series_leakage_rows": int(leaked_series_rows),
        "series_leakage_rate": round(leaked_series_rows / max(1, mapped_test), 4),
        "users_with_series_leakage": int(len(leaked_users)),
        "train_items_per_test_user_min": int(min(cnts)) if cnts else 0,
        "train_items_per_test_user_median": float(np.median(cnts)) if cnts else 0.0,
        "train_items_per_test_user_max": int(max(cnts)) if cnts else 0,
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading Fanji EmbeddingGemma 256D snapshot...")
    catalog = Catalog.load()
    print(f"  Catalog loaded: {catalog.n_items:,} anime ({int(catalog.non_nsfw_mask.sum()):,} non-NSFW, "
          f"{len(catalog.valid_entry_indices):,} valid mainline entries)")

    b15m_root = BANGUMI15M_DIR / "bangumi15M"
    raw_csv = b15m_root / "raw_data" / "AnonymousUserCollection.csv"
    subj_csv = b15m_root / "raw_data" / "Subjects.csv"

    print("[2/5] Reading and auditing bangumi15M raw_data/AnonymousUserCollection.csv...")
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
    raw_rows = len(df)
    raw_users = int(df["user_id"].nunique())
    raw_subjects = int(df["subject_id"].nunique())
    print(f"  Raw rows: {raw_rows:,} | unique users: {raw_users:,} | unique subjects: {raw_subjects:,}")

    # Check exact duplicates & (user_id, subject_id) duplicates
    exact_dups = int(df.duplicated().sum())
    pair_dups = int(df.duplicated(subset=["user_id", "subject_id"]).sum())
    print(f"  Exact duplicate rows: {exact_dups:,} | (user_id, subject_id) duplicates: {pair_dups:,}")

    # Parse timestamps (ISO string with +08:00 -> unix seconds, Pandas 2 & 3 safe!)
    ts_series = pd.to_datetime(df["updated_at"], errors="coerce", utc=True)
    min_ts_str = str(ts_series.min())
    max_ts_str = str(ts_series.max())
    ts_int = ts_series.dt.as_unit("s").astype("int64").values
    df["ts"] = ts_int

    # Deduplicate keeping latest updated_at per (user_id, subject_id)
    df = df.sort_values("ts", kind="mergesort")
    df = df.drop_duplicates(subset=["user_id", "subject_id"], keep="last")
    dedup_rows = len(df)
    print(f"  Deduplicated rows: {dedup_rows:,} (removed {raw_rows - dedup_rows:,} duplicates)")

    # Map status strings to ints
    status_counts_raw = df["type"].value_counts().to_dict()
    df["status"] = df["type"].map(STATUS_STR_TO_INT).fillna(0).astype(np.int8)
    invalid_status = int((df["status"] == 0).sum())
    invalid_rating = int(((df["rating"] < 0) | (df["rating"] > 10)).sum())
    non_anime_type = int((df["subject_type"] != 2).sum())
    rating_dist = {str(k): int(v) for k, v in df["rating"].value_counts().sort_index().items()}
    rated_rows = int((df["rating"] > 0).sum())

    # Year distribution of interactions
    years = pd.to_datetime(df["ts"], unit="s", utc=True).dt.year
    year_counts = {str(int(k)): int(v) for k, v in years.value_counts().sort_index().items()}

    # Audit Subjects.csv briefly
    subj_meta_audit = {}
    if subj_csv.exists():
        df_s = pd.read_csv(subj_csv, usecols=["id", "type", "nsfw", "date"])
        anime_s = df_s[df_s["type"] == 2]
        b15m_anime_ids = set(anime_s["id"].astype(int).values)
        fanji_ids = set(catalog.id_to_idx.keys())
        subj_meta_audit = {
            "subjects_csv_total_rows": int(len(df_s)),
            "subjects_csv_anime_rows": int(len(anime_s)),
            "subjects_csv_anime_in_fanji": int(len(b15m_anime_ids & fanji_ids)),
            "subjects_csv_anime_not_in_fanji": int(len(b15m_anime_ids - fanji_ids)),
            "fanji_anime_not_in_subjects_csv": int(len(fanji_ids - b15m_anime_ids)),
        }

    # Map subject_id -> Fanji catalog idx
    print("[3/5] Mapping bangumi15M interactions to Fanji EmbeddingGemma 256D catalog...")
    max_sid = max(int(df["subject_id"].max()), int(catalog.idx_to_id.max()))
    sid_to_idx_arr = np.full(max_sid + 1, -1, dtype=np.int32)
    for idx, sid in enumerate(catalog.idx_to_id):
        sid_to_idx_arr[int(sid)] = idx

    sids = df["subject_id"].values
    mapped_idx = np.where((sids >= 0) & (sids <= max_sid), sid_to_idx_arr[np.clip(sids, 0, max_sid)], -1)
    df["item_idx"] = mapped_idx

    in_fanji_mask = mapped_idx >= 0
    in_fanji_rows = int(in_fanji_mask.sum())
    nsfw_mapped_mask = np.zeros(len(df), dtype=bool)
    nsfw_mapped_mask[in_fanji_mask] = ~catalog.non_nsfw_mask[mapped_idx[in_fanji_mask]]
    non_nsfw_mask = in_fanji_mask & (~nsfw_mapped_mask)
    non_nsfw_rows = int(non_nsfw_mask.sum())

    # Catalog item coverage breakdown
    interacted_items = set(np.unique(mapped_idx[non_nsfw_mask]).tolist())
    fanji_non_nsfw_pre = [s.idx for s in catalog.subjects if not s.nsfw and (not s.date or s.date <= "2023-05-07")]
    fanji_non_nsfw_post = [s.idx for s in catalog.subjects if not s.nsfw and s.date > "2023-05-07"]
    fanji_pop500_pre = [s.idx for s in catalog.subjects if not s.nsfw and s.rating_total >= 500 and (not s.date or s.date <= "2023-05-07")]
    fanji_pop500_post = [s.idx for s in catalog.subjects if not s.nsfw and s.rating_total >= 500 and s.date > "2023-05-07"]

    cov_pre = sum(1 for i in fanji_non_nsfw_pre if i in interacted_items)
    cov_post = sum(1 for i in fanji_non_nsfw_post if i in interacted_items)
    cov_pop500_pre = sum(1 for i in fanji_pop500_pre if i in interacted_items)
    cov_pop500_post = sum(1 for i in fanji_pop500_post if i in interacted_items)

    print(f"  Mapped to Fanji catalog: {in_fanji_rows:,} / {dedup_rows:,} ({in_fanji_rows/dedup_rows:.2%})")
    print(f"  Mapped non-NSFW: {non_nsfw_rows:,} ({non_nsfw_rows/dedup_rows:.2%}), NSFW excluded: {int(nsfw_mapped_mask.sum()):,}")
    print(f"  Fanji non-NSFW coverage <=2023-05-07: {cov_pre:,}/{len(fanji_non_nsfw_pre):,} ({cov_pre/max(1,len(fanji_non_nsfw_pre)):.2%})")
    print(f"  Fanji non-NSFW coverage > 2023-05-07: {cov_post:,}/{len(fanji_non_nsfw_post):,} ({cov_post/max(1,len(fanji_non_nsfw_post)):.2%}) [TRUE NEW-ITEM GAP!]")
    print(f"  Popular (>=500 votes) <=2023-05-07 coverage: {cov_pop500_pre:,}/{len(fanji_pop500_pre):,} ({cov_pop500_pre/max(1,len(fanji_pop500_pre)):.2%})")

    # Audit original train_test_split_task1
    print("  Auditing original bangumi15M train_test_split_task1...")
    task1_audit = audit_task1_split(catalog, b15m_root)
    print(f"  Task1 audit: {task1_audit}")

    # Filter to valid mapped non-NSFW anime interactions
    df = df.loc[non_nsfw_mask, ["user_id", "item_idx", "status", "rating", "ts"]].copy()
    df["user_code"], user_uniques = pd.factorize(df["user_id"], sort=False)
    df["user_code"] = df["user_code"].astype(np.int32)
    df["item_idx"] = df["item_idx"].astype(np.int32)
    df["status"] = df["status"].astype(np.int8)
    df["rating"] = df["rating"].astype(np.int8)
    n_mapped_users = len(user_uniques)

    # Sort by user_code, ts so each user's slice is contiguous and chronological!
    df = df.sort_values(["user_code", "ts", "item_idx"], kind="mergesort")
    u_arr = df["user_code"].values
    i_arr = df["item_idx"].values
    s_arr = df["status"].values
    r_arr = df["rating"].values
    t_arr = df["ts"].values

    # Build user slice boundaries
    u_counts = np.bincount(u_arr, minlength=n_mapped_users)
    u_offsets = np.zeros(n_mapped_users + 1, dtype=np.int64)
    np.cumsum(u_counts, out=u_offsets[1:])

    # User activity stats
    u_active_ge5 = int((u_counts >= 5).sum())
    u_active_ge20 = int((u_counts >= 20).sum())
    print(f"  Mapped non-NSFW users: {n_mapped_users:,} (>=5 items: {u_active_ge5:,}, >=20 items: {u_active_ge20:,})")

    # Precompute item -> series integer id & entry_idx for fast user cohorting
    unique_series = list(catalog.series_to_indices.keys())
    series_to_sid = {sk: idx for idx, sk in enumerate(unique_series)}
    item_series_id = np.array([series_to_sid[sk] for sk in catalog.idx_to_series], dtype=np.int32)
    item_entry_idx = catalog.entry_idx_for_item

    # [4/5] Identify stratified benchmark users (Validation 1,000 + Test 5,000)
    print("[4/5] Building stratified temporal whole-series holdout splits (Val=1,000, Test=5,000)...")
    rng = np.random.default_rng(SEED)

    # First pass: determine positive eligible series count for users with >= 5 interactions
    # Positive eligible interaction: status in {COLLECT, DOING} and (rating == 0 or rating >= 7) and entry_idx >= 0
    is_pos_elig = ((s_arr == STATUS_COLLECT) | (s_arr == STATUS_DOING)) & ((r_arr == 0) | (r_arr >= 7)) & (item_entry_idx[i_arr] >= 0)

    cohort_candidates: Dict[str, List[int]] = {
        "cold_5_14": [],
        "medium_15_49": [],
        "active_50_199": [],
        "heavy_200+": [],
    }

    # Scan users with >= 5 total interactions
    cand_users = np.flatnonzero(u_counts >= 5)
    # Shuffle deterministically and sample generously from each cohort
    perm_users = rng.permutation(cand_users)
    target_pool_per_cohort = 3000  # enough to pick 1500+ cleanly

    for u in perm_users:
        if all(len(v) >= target_pool_per_cohort for v in cohort_candidates.values()):
            break
        lo, hi = u_offsets[u], u_offsets[u + 1]
        pos_mask = is_pos_elig[lo:hi]
        if int(pos_mask.sum()) < 5:
            continue
        pos_items = i_arr[lo:hi][pos_mask]
        n_pos_series = len(set(item_series_id[pos_items].tolist()))
        if n_pos_series < 5:
            continue
        if n_pos_series <= 14:
            c = "cold_5_14"
        elif n_pos_series <= 49:
            c = "medium_15_49"
        elif n_pos_series <= 199:
            c = "active_50_199"
        else:
            c = "heavy_200+"
        if len(cohort_candidates[c]) < target_pool_per_cohort:
            cohort_candidates[c].append(int(u))

    for c, lst in cohort_candidates.items():
        print(f"  Cohort {c:14s}: candidate pool {len(lst):,}")

    # Assign disjoint Val (600 in_train + 400 unseen) and Test (3,000 in_train + 2,000 unseen)
    val_in_users: Set[int] = set()
    val_unseen_users: Set[int] = set()
    test_in_users: Set[int] = set()
    test_unseen_users: Set[int] = set()
    user_cohort_map: Dict[int, str] = {}

    for c, lst in cohort_candidates.items():
        # 150 val_in, 100 val_unseen, 750 test_in, 500 test_unseen -> 1,500 per cohort!
        p = 0
        for u in lst[p : p + 150]:
            val_in_users.add(u)
            user_cohort_map[u] = c
        p += 150
        for u in lst[p : p + 100]:
            val_unseen_users.add(u)
            user_cohort_map[u] = c
        p += 100
        for u in lst[p : p + 750]:
            test_in_users.add(u)
            user_cohort_map[u] = c
        p += 750
        for u in lst[p : p + 500]:
            test_unseen_users.add(u)
            user_cohort_map[u] = c

    all_unseen_users = val_unseen_users | test_unseen_users
    all_eval_users = val_in_users | val_unseen_users | test_in_users | test_unseen_users
    print(f"  Selected Val: {len(val_in_users)} in-train + {len(val_unseen_users)} unseen = {len(val_in_users)+len(val_unseen_users)}")
    print(f"  Selected Test: {len(test_in_users)} in-train + {len(test_unseen_users)} unseen = {len(test_in_users)+len(test_unseen_users)}")

    # Build temporal whole-series holdout for every eval user, and construct mask of interactions kept in CF training!
    keep_in_train = np.ones(len(u_arr), dtype=bool)
    eval_user_records: Dict[int, dict] = {}

    for u in all_eval_users:
        lo, hi = u_offsets[u], u_offsets[u + 1]
        u_items = i_arr[lo:hi]
        u_status = s_arr[lo:hi]
        u_rating = r_arr[lo:hi]
        u_ts = t_arr[lo:hi]
        u_pos = is_pos_elig[lo:hi]

        # Compute latest timestamp per positive eligible series
        series_latest_ts: Dict[str, int] = {}
        series_entry: Dict[str, int] = {}
        for k in range(hi - lo):
            if not u_pos[k]:
                continue
            idx = int(u_items[k])
            sk = catalog.idx_to_series[idx]
            ts_val = int(u_ts[k])
            if sk not in series_latest_ts or ts_val > series_latest_ts[sk]:
                series_latest_ts[sk] = ts_val
            series_entry[sk] = int(item_entry_idx[idx])

        ordered_series = sorted(series_latest_ts.items(), key=lambda x: (x[1], x[0]))
        n_pos_s = len(ordered_series)
        n_hold = min(5, max(1, int(round(0.20 * n_pos_s))))
        held_series_list = ordered_series[-n_hold:]
        held_series_set = {sk for sk, _ in held_series_list}
        held_entries_set = {series_entry[sk] for sk in held_series_set}
        cutoff_ts = float(held_series_list[0][1])

        # Build clean non-leaking history (remove ALL members of held_series_set!)
        hist: List[Tuple[int, int, float]] = []
        hist_ts: List[float] = []
        is_unseen = u in all_unseen_users
        for k in range(hi - lo):
            idx = int(u_items[k])
            sk = catalog.idx_to_series[idx]
            if is_unseen:
                keep_in_train[lo + k] = False
            if sk in held_series_set:
                keep_in_train[lo + k] = False
            else:
                hist.append((idx, int(u_status[k]), float(u_rating[k])))
                hist_ts.append(float(u_ts[k]))

        eval_user_records[u] = {
            "raw_user_code": u,
            "cohort": user_cohort_map[u],
            "is_unseen": is_unseen,
            "history": hist,
            "history_ts": hist_ts,
            "eval_now_ts": cutoff_ts,
            "target_series": held_series_set,
            "target_entries": held_entries_set,
        }

    # Build CF training user re-indexing (only users with >= 1 kept training interaction, excluding unseen users!)
    print("[5/5] Building sparse CF training matrices & explicit rating arrays...")
    tr_u_raw = u_arr[keep_in_train]
    tr_i = i_arr[keep_in_train]
    tr_s = s_arr[keep_in_train]
    tr_r = r_arr[keep_in_train]

    # Compute positive preference weights for CF matrices
    tr_w = compute_pref_weight(tr_s, tr_r)
    pos_cf_mask = tr_w > 0

    # Keep only training users with >= 2 positive CF interactions (always keep in_train eval users!)
    raw_to_train_u: Dict[int, int] = {}
    pos_u_counts = np.bincount(tr_u_raw[pos_cf_mask], minlength=n_mapped_users)
    kept_train_users = np.flatnonzero((pos_u_counts >= 2) | np.isin(np.arange(n_mapped_users), list(val_in_users | test_in_users)))
    # Make strictly sure NO unseen user is in kept_train_users!
    unseen_arr = np.array(sorted(all_unseen_users), dtype=np.int32)
    kept_train_users = np.setdiff1d(kept_train_users, unseen_arr, assume_unique=False)

    raw_to_train_arr = np.full(n_mapped_users, -1, dtype=np.int32)
    raw_to_train_arr[kept_train_users] = np.arange(len(kept_train_users), dtype=np.int32)
    n_train_users = len(kept_train_users)

    # Filter CF interactions to kept_train_users
    cf_u = raw_to_train_arr[tr_u_raw[pos_cf_mask]]
    valid_cf = cf_u >= 0
    cf_u = cf_u[valid_cf]
    cf_i = tr_i[pos_cf_mask][valid_cf]
    cf_w = tr_w[pos_cf_mask][valid_cf]

    train_ui_weighted = sp.csr_matrix((cf_w, (cf_u, cf_i)), shape=(n_train_users, catalog.n_items), dtype=np.float32)
    train_ui_binary = sp.csr_matrix((np.ones(len(cf_w), dtype=np.float32), (cf_u, cf_i)), shape=(n_train_users, catalog.n_items), dtype=np.float32)

    # Explicit 1-10 ratings in training split (for Manhai-Deep MSE & rating analysis)
    exp_mask = (tr_r >= 1) & (tr_r <= 10)
    exp_u = raw_to_train_arr[tr_u_raw[exp_mask]]
    valid_exp = exp_u >= 0
    exp_u = exp_u[valid_exp].astype(np.int32)
    exp_i = tr_i[exp_mask][valid_exp].astype(np.int32)
    exp_r = tr_r[exp_mask][valid_exp].astype(np.float32)

    # Compute item training counts & long-tail threshold (bottom 80% of interacted items by count)
    item_train_counts = np.diff(train_ui_binary.tocsc().indptr).astype(np.int32)
    interacted_counts = item_train_counts[item_train_counts > 0]
    tail_threshold = int(np.percentile(interacted_counts, 80))  # bottom 80% of interacted anime!
    print(f"  Train CF matrix: {n_train_users:,} users x {catalog.n_items:,} items | nnz={train_ui_weighted.nnz:,}")
    print(f"  Train explicit ratings: {len(exp_r):,} | Long-tail threshold (p80 of interacted items): <= {tail_threshold} interactions")

    # Finalize EvalUser objects with long-tail tags & dominant genre tags
    def build_eval_list(user_set: Set[int]) -> List[EvalUser]:
        out: List[EvalUser] = []
        for raw_u in sorted(user_set):
            rec = eval_user_records[raw_u]
            tr_u_idx = -1 if rec["is_unseen"] else int(raw_to_train_arr[raw_u])
            # For unseen users, give a unique negative or offset id for dictionary keying: use raw_u + 10_000_000 if unseen?
            # Even cleaner: EvalUser.user_idx = unique eval id (raw_user_code), and store train_user_idx separately?
            # Wait: evaluator keys recommendations by u.user_idx! So let's keep u.user_idx = raw_u (guaranteed unique!)
            # and store train_user_idx in a side mapping OR let's attach raw_user_id = train_user_idx!
            # Wait: check EvalUser fields: user_idx, raw_user_id -> let's set user_idx = raw_u (unique!) and raw_user_id = tr_u_idx (-1 if unseen)!
            tail_sks = set()
            for sk in rec["target_series"]:
                e_idx = catalog.series_to_entry_idx.get(sk, -1)
                if e_idx >= 0 and item_train_counts[e_idx] <= tail_threshold:
                    tail_sks.add(sk)
            dom_tags = user_dominant_tags(catalog, rec["history"], top_n=5)
            out.append(EvalUser(
                user_idx=int(raw_u),
                raw_user_id=int(tr_u_idx),  # >=0 if in train matrix, -1 if unseen fold-in user!
                cohort=rec["cohort"],
                is_unseen=rec["is_unseen"],
                history=rec["history"],
                target_series=rec["target_series"],
                target_entries=rec["target_entries"],
                tail_target_series=tail_sks,
                dominant_tags=dom_tags,
                history_timestamps=rec["history_ts"],
                eval_now_ts=rec["eval_now_ts"],
            ))
        return out

    eval_val = build_eval_list(val_in_users | val_unseen_users)
    eval_test = build_eval_list(test_in_users | test_unseen_users)

    # Build dedicated New-Item Cold-Start benchmark (300 real 2021-2023 anime series masked to 0 CF interactions!)
    recent_series_candidates = []
    for sk, e_idx in catalog.series_to_entry_idx.items():
        s = catalog.subjects[e_idx]
        if s.date >= "2021-01-01" and s.date <= "2023-05-07" and item_train_counts[e_idx] >= 50:
            recent_series_candidates.append(sk)
    rng_cold = np.random.default_rng(SEED + 99)
    n_cold_series = min(300, len(recent_series_candidates))
    cold_series_set = set(rng_cold.choice(recent_series_candidates, size=n_cold_series, replace=False).tolist())
    cold_item_indices = sorted({i for sk in cold_series_set for i in catalog.series_to_indices[sk]})

    # Find test users who have at least 1 of these cold_series_set in their target_series
    cold_item_test_users = [
        u for u in eval_test if len(u.target_series & cold_series_set) > 0
    ]
    print(f"  New-item cold-start benchmark: {len(cold_series_set)} masked 2021-2023 series "
          f"({len(cold_item_indices)} items), {len(cold_item_test_users)} test users with >=1 cold-item target")

    # Save reusable local dataset artifacts (including train timestamps for time-window & scale experiments!)
    cf_ts = t_arr[keep_in_train][pos_cf_mask][valid_cf].astype(np.int64)
    sp.save_npz(DATASET_DIR / "train_ui_weighted.npz", train_ui_weighted)
    sp.save_npz(DATASET_DIR / "train_ui_binary.npz", train_ui_binary)
    np.savez_compressed(DATASET_DIR / "train_cf_edges.npz", u=cf_u.astype(np.int32), i=cf_i.astype(np.int32), w=cf_w.astype(np.float32), ts=cf_ts)
    np.savez_compressed(DATASET_DIR / "explicit_ratings.npz", u=exp_u, i=exp_i, r=exp_r)
    with (DATASET_DIR / "eval_val.pkl").open("wb") as f:
        pickle.dump(eval_val, f)
    with (DATASET_DIR / "eval_test.pkl").open("wb") as f:
        pickle.dump(eval_test, f)
    with (DATASET_DIR / "cold_item_benchmark.pkl").open("wb") as f:
        pickle.dump({
            "cold_series": sorted(cold_series_set),
            "cold_item_indices": cold_item_indices,
            "cold_test_users": cold_item_test_users,
        }, f)

    dataset_meta = {
        "n_train_users": int(n_train_users),
        "n_items": int(catalog.n_items),
        "train_nnz": int(train_ui_weighted.nnz),
        "explicit_train_ratings": int(len(exp_r)),
        "long_tail_threshold": int(tail_threshold),
        "val_users": len(eval_val),
        "test_users": len(eval_test),
        "cold_item_series": len(cold_series_set),
        "cold_item_test_users": len(cold_item_test_users),
        "snapshot_vector_version": catalog.manifest["vectorVersion"],
        "snapshot_base_sha256": catalog.manifest["base"]["sha256"],
    }
    (DATASET_DIR / "dataset_meta.json").write_text(json.dumps(dataset_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save comprehensive audit report
    audit = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources": {
            "bangumi15m": {
                "url": "https://www.kaggle.com/datasets/klion23/bangumi15m",
                "accessibility": "Publicly downloadable via Kaggle API v1 without auth (387.3 MB zip, 2.00 GB uncompressed)",
                "zip_bytes": int(BANGUMI15M_ZIP.stat().st_size) if BANGUMI15M_ZIP.exists() else 0,
                "kaggle_license_field": "Unknown",
                "authorization_scope": "Compiled from public Bangumi (bgm.tv) user collections with anonymized 16-char user_id and no comments. No explicit open-source/commercial license declared by uploader klion23 -> strictly suitable for local offline algorithm research and evaluation; NOT cleared for direct production redistribution or shipping.",
                "time_range_utc": {"min": min_ts_str, "max": max_ts_str},
                "freshness_gap_days_vs_snapshot": 1304,
                "raw_rows": raw_rows,
                "raw_unique_users": raw_users,
                "raw_unique_subjects": raw_subjects,
                "exact_duplicate_rows": exact_dups,
                "user_subject_duplicate_rows": pair_dups,
                "deduplicated_rows": dedup_rows,
                "invalid_status_rows": invalid_status,
                "invalid_rating_rows": invalid_rating,
                "non_anime_subject_type_rows": non_anime_type,
                "status_distribution_dedup": {str(k): int(v) for k, v in status_counts_raw.items()},
                "rated_rows_dedup": rated_rows,
                "rated_ratio_dedup": round(rated_rows / max(1, dedup_rows), 4),
                "rating_distribution_dedup": rating_dist,
                "year_distribution_dedup": year_counts,
                "subjects_csv_audit": subj_meta_audit,
                "original_task1_split_audit": task1_audit,
            },
            "windrises_recommendation": {
                "url": "https://github.com/windrises/recommendation",
                "accessibility": "Public GitHub repository (116 KB, master branch, last pushed 2019-11-06); raw data links point to legacy Google Drive / Baidu Pan",
                "license": "None declared (no LICENSE file in repo)",
                "authorization_scope": "Algorithmic architecture reference only (clean-room PyTorch reimplementation in our research pipeline).",
                "original_dataset_size": "51,570 users x 11,324 subjects, ~3.18M explicit ratings (crawled 2018-05-06)",
                "core_architecture": "bgm-deep.py: Embedding(user, 500) + Embedding(item, 500) -> Concat -> Dropout(0.2) -> Dense(1000,ReLU) -> Dropout(0.5) -> Dense(250,ReLU) -> Dropout(0.5) -> Dense(62,ReLU) -> Dropout(0.5) -> Dense(1,linear), trained with MSE loss on explicit 1-10 ratings only.",
            },
            "fanji_embeddinggemma_snapshot": {
                "url": "https://snapshot.junmeng.work/recommend/v1/manifest",
                "vector_version": catalog.manifest["vectorVersion"],
                "archive_revision": catalog.manifest["source"]["archiveRevision"],
                "base_sha256": catalog.manifest["base"]["sha256"],
                "dimension": 256,
                "model": catalog.manifest["model"],
                "total_anime": catalog.n_items,
                "non_nsfw_anime": int(catalog.non_nsfw_mask.sum()),
                "nsfw_anime": int((~catalog.non_nsfw_mask).sum()),
                "valid_mainline_entries": len(catalog.valid_entry_indices),
            },
        },
        "subject_id_mapping": {
            "dedup_interactions_mapped_to_fanji_all": in_fanji_rows,
            "dedup_interactions_mapped_rate_all": round(in_fanji_rows / max(1, dedup_rows), 4),
            "dedup_interactions_mapped_non_nsfw": non_nsfw_rows,
            "dedup_interactions_mapped_rate_non_nsfw": round(non_nsfw_rows / max(1, dedup_rows), 4),
            "dedup_interactions_nsfw_excluded": int(nsfw_mapped_mask.sum()),
            "dedup_interactions_unmapped": int(dedup_rows - in_fanji_rows),
            "fanji_non_nsfw_pre_cutoff_total": len(fanji_non_nsfw_pre),
            "fanji_non_nsfw_pre_cutoff_covered": cov_pre,
            "fanji_non_nsfw_pre_cutoff_rate": round(cov_pre / max(1, len(fanji_non_nsfw_pre)), 4),
            "fanji_non_nsfw_post_cutoff_total": len(fanji_non_nsfw_post),
            "fanji_non_nsfw_post_cutoff_covered": cov_post,
            "fanji_non_nsfw_post_cutoff_rate": round(cov_post / max(1, len(fanji_non_nsfw_post)), 4),
            "fanji_popular500_pre_cutoff_total": len(fanji_pop500_pre),
            "fanji_popular500_pre_cutoff_covered": cov_pop500_pre,
            "fanji_popular500_pre_cutoff_rate": round(cov_pop500_pre / max(1, len(fanji_pop500_pre)), 4),
            "fanji_popular500_post_cutoff_total": len(fanji_pop500_post),
            "fanji_popular500_post_cutoff_covered": cov_pop500_post,
        },
        "local_experiment_dataset": dataset_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = RESULTS_DIR / "data_audit.json"
    out_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s! Audit saved to {out_path}")


if __name__ == "__main__":
    main()
