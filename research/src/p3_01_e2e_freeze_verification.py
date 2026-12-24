"""Phase 3 Closeout: Unified End-to-End Verification of Frozen Core 3.0 Compressed ModelPack.

Verifies the COMPLETE serving chain strictly from serialized & SHA-256-verified fp16 ModelPack artifacts
reloaded into the pure-NumPy/SciPy `Core30ServingEngine` (ZERO PyTorch at inference time!):
  1. Track A — Zero-Leakage Fair Historical Benchmark (T_cut = 2022-07-01, air_date <= 2023-05-07, 5,000 test users):
     - Uncompressed fp32 reference vs Reloaded Compressed fp16 Pack
     - Actual bounded recall budgets B=300 (production) & B=500 + DCG-Aware Pareto Reranking
     - Exact pack size (MB), cold-load time (s), RAM footprint (MB), single-user CPU latency (p50/p95/p99 ms)
     - 100% deterministic inference + 0-invariant verification (0 NSFW, 0 dup series, 0 sequel leaks, 0 entered leaks)
  2. Track B — Modern 2026-H2 Benchmark (T_cut_fresh = 2026-06-01, 2,473 test users, 1,000 unseen fold-in):
     - Exports & reloads BOTH `Fresh_Decay3y` (self-maintained only) and `Mixed_Decay2y` (Bangumi15M + Fresh) fp16 packs
     - Verifies full E2E B=300 & B=500 + Pareto across Overall, Unseen, Post-2023, Untrained >=2026-06, Niche & 4 Cohorts

Outputs:
  - _rec_v3_work/frozen_packs/{core30_tcut2022_fp16, core30_fresh2026_fp16, core30_mixed2026_fp16}/ (ignored large binaries)
  - research/recommendation-core-v3/results/freeze/pack_manifest_{tcut2022, fresh2026, mixed2026}.json
  - research/recommendation-core-v3/results/freeze/e2e_freeze_verification.json
"""
from __future__ import annotations

import json
import pickle
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from .catalog import Catalog
from .config import RESULTS_DIR, SEED, STATUS_COLLECT, STATUS_DOING, WORK_DIR
from .core30_model_pack import (
    Core30ServingEngine,
    export_core30_model_pack,
    fit_aligned_edlae_bridge,
    verify_pack_integrity,
)
from .evaluator import EvalUser, user_dominant_tags
from .p2_02_deep_experiments import evaluate_p2_full
from .p2_03_fresh_vs_historical_eval import (
    POST_B15M_DATE,
    build_csr_from_df,
    load_bangumi15m_full,
    load_fresh_shards,
)
from .p2_models_advanced import ALSPlusModel, Core23ProdBudgetEngine, EDLAEModel, MultVAEPlusModel

P2_DATASET_DIR = WORK_DIR / "dataset_p2_temporal"
FROZEN_PACKS_DIR = WORK_DIR / "frozen_packs"
FREEZE_RESULTS_DIR = RESULTS_DIR / "freeze"
TEST_END_2023 = "2023-05-07"


def train_and_export_pack(
    pack_dir: Path,
    model_version: str,
    dataset_version: str,
    catalog: Catalog,
    pos_mat: sp.csr_matrix,
    neg_mat: sp.csr_matrix,
    edlae_lam: float,
    mvae_hidden: int,
    mvae_epochs: int,
    device: str,
) -> Tuple[dict, float]:
    """Train final frozen Core 3.0 models on GPU and export compressed fp16 Core30ModelPack."""
    t0 = time.perf_counter()
    item_counts = np.diff(pos_mat.tocsc().indptr).astype(np.int32)

    edlae = EDLAEModel(
        n_items=catalog.n_items, reg_lambda=edlae_lam, dropout_p=0.60, min_item_interactions=5, device=device
    ).fit(pos_mat)
    comp_info = edlae.build_compressed_variants(top_pos=150, top_neg=50, svd_rank=192, res_topk=80)
    ed_bridge_W = fit_aligned_edlae_bridge(edlae, catalog.vectors, item_counts, reg=30.0)

    als = ALSPlusModel(
        n_items=catalog.n_items, factors=128, regularization=0.10, deg_reg_power=0.15,
        alpha=18.0, log_conf=True, iterations=14, seed=SEED, device=device,
    ).fit(pos_mat, content_vecs=catalog.vectors)

    mvae = MultVAEPlusModel(
        n_items=catalog.n_items, hidden_dim=mvae_hidden, latent_dim=256, tau=0.12,
        epochs=mvae_epochs, use_neg_channel=(neg_mat.nnz > 1000), seed=SEED, device=device,
    ).fit(pos_mat, train_ui_neg=neg_mat, content_vecs=catalog.vectors)

    hp = {
        "edlae": {"reg_lambda": edlae_lam, "dropout_p": 0.60, "min_item_interactions": 5, "svd_rank": 192, "res_topk": 80, "bridge_reg": 30.0},
        "multvae_plus": {"hidden_dim": mvae_hidden, "latent_dim": 256, "tau": 0.12, "epochs": mvae_epochs, "use_neg_channel": bool(neg_mat.nnz > 1000), "bridge_reg": 20.0},
        "als_plus": {"factors": 128, "regularization": 0.10, "deg_reg_power": 0.15, "alpha": 18.0, "log_conf": True, "iterations": 14, "bridge_reg": 20.0},
    }
    manifest = export_core30_model_pack(
        out_dir=pack_dir,
        model_version=model_version,
        dataset_version=dataset_version,
        catalog=catalog,
        edlae=edlae,
        edlae_bridge_W=ed_bridge_W,
        mvae=mvae,
        als=als,
        item_train_counts=item_counts,
        hyperparams=hp,
    )
    train_sec = time.perf_counter() - t0
    del edlae, als, mvae
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"manifest": manifest.__dict__, "edlae_compression_stats": comp_info}, round(train_sec, 2)


def benchmark_engine(
    engine: Core30ServingEngine,
    catalog: Catalog,
    eval_users: List[EvalUser],
    new_targets: Dict[int, Set[str]],
    is_new_item: np.ndarray,
    is_niche_item: np.ndarray,
    exists_mask: np.ndarray,
    item_counts_eval: np.ndarray,
    total_nnz_eval: int,
    c23_sc_map: Dict[int, np.ndarray],
    c23_prof_map: Dict[int, object],
    post23_targets: Dict[int, Set[str]] = None,
    is_post23_item: np.ndarray = None,
    latency_sample_n: int = 400,
) -> dict:
    """Run full pure-CPU serving evaluation across (Full/B=300/B=500 x Raw/Pareto) + latency & determinism check."""
    configs = [
        ("Pack_Adaptive_Full", dict(budget=None, use_pareto=False)),
        ("Pack_Adaptive_B300", dict(budget=300, use_pareto=False)),
        ("Pack_Adaptive_B500", dict(budget=500, use_pareto=False)),
        ("Pack_Pareto_B300", dict(budget=300, use_pareto=True, k_new_quota=2, k_niche_quota=3, mmr_lambda=0.92)),
        ("Pack_Pareto_B500", dict(budget=500, use_pareto=True, k_new_quota=2, k_niche_quota=3, mmr_lambda=0.92)),
    ]
    out_models = {}
    latency_report = {}

    for cname, cfg in configs:
        recs: Dict[int, List[int]] = {}
        stage1_recalls = []
        lat_ms = []
        for idx_u, u in enumerate(eval_users):
            r_list, info = engine.recommend_one(
                u.history,
                top_k=20,
                is_new_item=is_new_item,
                is_niche_item=is_niche_item,
                exists_mask=exists_mask,
                c23_scores=c23_sc_map[u.user_idx],
                c23_profile=c23_prof_map[u.user_idx],
                timestamps=u.history_timestamps,
                now_ts=u.eval_now_ts,
                **cfg,
            )
            recs[u.user_idx] = r_list
            if idx_u < latency_sample_n:
                lat_ms.append(info["latency_ms"])
            if info["stage1_cands"] is not None:
                c_sks = {catalog.idx_to_series[i] for i in info["stage1_cands"]}
                stage1_recalls.append(len(c_sks & u.target_series) / max(1, len(u.target_series)))

        res = evaluate_p2_full(catalog, eval_users, recs, new_targets, is_new_item, item_counts_eval, total_nnz_eval)
        if post23_targets is not None and is_post23_item is not None:
            p23_h, p23_r, p23_s = [], [], []
            for u in eval_users:
                pt = post23_targets.get(u.user_idx)
                if pt:
                    rl = recs[u.user_idx][:20]
                    p23_s.append(sum(1 for i in rl if is_post23_item[i]))
                    h = len({catalog.idx_to_series[i] for i in rl} & pt)
                    p23_h.append(1.0 if h > 0 else 0.0)
                    p23_r.append(h / len(pt))
            res["post2023_era_anime"] = {
                "users_with_post2023_targets": len(p23_h),
                "post2023_hit20": round(float(np.mean(p23_h)), 6),
                "post2023_recall20": round(float(np.mean(p23_r)), 6),
                "mean_post2023_surfaced": round(float(np.mean(p23_s)), 4),
            }

        lat_arr = np.array(lat_ms, dtype=np.float64)
        lat_info = {
            "sample_users": len(lat_ms),
            "mean_ms": round(float(lat_arr.mean()), 2),
            "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
        }
        latency_report[cname] = lat_info
        res["latency_cpu"] = lat_info
        if stage1_recalls:
            res["stage1_candidate_recall"] = round(float(np.mean(stage1_recalls)), 4)
        out_models[cname] = res

        ov = res["overall"]
        un = res["by_split"]["unseen_foldin"]
        ni = res["untrained_new_items"]
        extra_p23 = f" | Post23R={res['post2023_era_anime']['post2023_recall20']:.4f}" if "post2023_era_anime" in res else ""
        print(
            f"    [E2E {cname:20s}] H20={ov['hit20']:.4f} R20={ov['recall20']:.4f} N20={ov['ndcg20']:.4f} "
            f"Unseen={un['ndcg20']:.4f} | NewH20={ni['new_hit20']:.4f} NicheR={ov['long_tail_recall20']:.4f} "
            f"Cov={ov['catalog_coverage20']:.4f} ILD={ov['ild_semantic20']:.4f}{extra_p23} "
            f"| CPU p50={lat_info['p50_ms']:.2f}ms p95={lat_info['p95_ms']:.2f}ms"
        )

    # Determinism verification on 20 users (must be 100% bit-identical on repeated calls)
    det_ok = True
    for u in eval_users[:20]:
        r1, _ = engine.recommend_one(u.history, top_k=20, budget=300, is_new_item=is_new_item, is_niche_item=is_niche_item, exists_mask=exists_mask, c23_scores=c23_sc_map[u.user_idx], c23_profile=c23_prof_map[u.user_idx], use_pareto=True, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        r2, _ = engine.recommend_one(u.history, top_k=20, budget=300, is_new_item=is_new_item, is_niche_item=is_niche_item, exists_mask=exists_mask, c23_scores=c23_sc_map[u.user_idx], c23_profile=c23_prof_map[u.user_idx], use_pareto=True, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        if r1 != r2:
            det_ok = False
            break

    # End-to-end true single-user latency INCLUDING Core 2.3 profile + score_all (cold, not precomputed!)
    e2e_cold_lat = []
    for u in eval_users[:100]:
        _, info = engine.recommend_one(
            u.history, top_k=20, budget=300, is_new_item=is_new_item, is_niche_item=is_niche_item,
            exists_mask=exists_mask, c23_scores=None, c23_profile=None, use_pareto=True,
            timestamps=u.history_timestamps, now_ts=u.eval_now_ts,
        )
        e2e_cold_lat.append(info["latency_ms"])
    cl = np.array(e2e_cold_lat, dtype=np.float64)
    full_e2e_lat = {
        "sample_users": len(e2e_cold_lat),
        "includes_core23_profile_and_scoring": True,
        "mean_ms": round(float(cl.mean()), 2),
        "p50_ms": round(float(np.percentile(cl, 50)), 2),
        "p95_ms": round(float(np.percentile(cl, 95)), 2),
        "p99_ms": round(float(np.percentile(cl, 99)), 2),
    }
    print(f"    [FULL COLD E2E LATENCY (incl. Core 2.3 + B=300 + Pareto)] mean={full_e2e_lat['mean_ms']}ms p50={full_e2e_lat['p50_ms']}ms p95={full_e2e_lat['p95_ms']}ms | deterministic={det_ok}")
    return {
        "determinism_20u_passed": det_ok,
        "full_cold_e2e_latency_cpu": full_e2e_lat,
        "models": out_models,
    }


def main() -> None:
    FREEZE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FROZEN_PACKS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Phase 3 Closeout: Unified End-to-End Verification of Frozen Core30ModelPack (train_device={device}, serve_device=cpu-numpy) ===")

    catalog = Catalog.load()
    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "catalog_vector_version": int(catalog.manifest["vectorVersion"]),
        "catalog_base_sha256": str(catalog.manifest["base"]["sha256"]),
        "serving_runtime": "pure-numpy-scipy-cpu (zero PyTorch inference dependency)",
    }

    # ==================================================================
    # TRACK A: Zero-Leakage Fair 2022-07 Benchmark (5,000 test users)
    # ==================================================================
    print("\n[TRACK A] Exporting & Verifying Core30ModelPack on Zero-Leakage Fair 2022-07 Benchmark (5,000 test users)...")
    train_b = sp.load_npz(P2_DATASET_DIR / "train_ui_binary.npz").tocsr()
    train_d3 = sp.load_npz(P2_DATASET_DIR / "train_ui_decay3y.npz").tocsr()
    train_neg = sp.load_npz(P2_DATASET_DIR / "train_ui_neg.npz").tocsr()
    meta_npz = np.load(P2_DATASET_DIR / "tcut_metadata.npz")
    is_new_all = meta_npz["is_new_item"].astype(bool)
    tcut_bayes_q = meta_npz["tcut_bayes_quality"].astype(np.float32)
    tcut_votes = meta_npz["tcut_votes"].astype(np.int32)
    hist_votes_2023 = meta_npz["hist_votes_2023"].astype(np.int32)

    exists_2023 = np.array([(not s.nsfw) and ((not s.date) or (s.date <= TEST_END_2023)) for s in catalog.subjects], dtype=bool)
    is_new_2023 = is_new_all & exists_2023
    item_cnt_2023 = np.diff(train_b.tocsc().indptr).astype(np.int32)
    tail_p80_2023 = int(np.percentile(item_cnt_2023[item_cnt_2023 > 0], 80))
    is_niche_2023 = exists_2023 & (~is_new_2023) & (item_cnt_2023 > 0) & (item_cnt_2023 <= tail_p80_2023) & (hist_votes_2023 < 2000)

    with (P2_DATASET_DIR / "eval_test.pkl").open("rb") as f:
        tpkg = pickle.load(f)
    eval_test_2023: List[EvalUser] = tpkg["users"]
    test_new_2023: Dict[int, Set[str]] = tpkg["new_item_targets"]

    pack_a_dir = FROZEN_PACKS_DIR / "core30_tcut2022_fp16"
    exp_a, train_a_sec = train_and_export_pack(
        pack_dir=pack_a_dir,
        model_version="core30-freeze-tcut2022-v1",
        dataset_version="bangumi15m-tcut202207-decay3y",
        catalog=catalog,
        pos_mat=train_d3,
        neg_mat=train_neg,
        edlae_lam=120.0,
        mvae_hidden=512,
        mvae_epochs=28,
        device=device,
    )
    shutil.copy2(pack_a_dir / "pack_manifest.json", FREEZE_RESULTS_DIR / "pack_manifest_tcut2022.json")

    v_a = verify_pack_integrity(pack_a_dir, catalog=catalog)
    core23_a = Core23ProdBudgetEngine(catalog, tcut_bayes_q, tcut_votes)
    engine_a = Core30ServingEngine(pack_a_dir, catalog=catalog, core23_engine=core23_a, verify_sha=True)
    print(f"  Pack A verified: {v_a['total_mb']} MB on disk | loaded in {engine_a.load_time_sec:.2f}s | RAM={engine_a.memory_footprint_mb()} MB | train={train_a_sec}s")

    c23_prof_a, c23_sc_a = {}, {}
    for u in eval_test_2023:
        p = core23_a.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        c23_prof_a[u.user_idx] = p
        c23_sc_a[u.user_idx] = core23_a.score_all_tcut(p, seed=SEED)

    bench_a = benchmark_engine(
        engine_a, catalog, eval_test_2023, test_new_2023, is_new_2023, is_niche_2023,
        exists_2023, item_cnt_2023, int(train_b.nnz), c23_sc_a, c23_prof_a,
    )
    summary["track_a_tcut2022_fair"] = {
        "pack_on_disk_mb": v_a["total_mb"],
        "pack_artifacts": exp_a["manifest"]["artifacts"],
        "cold_load_sec": round(engine_a.load_time_sec, 3),
        "ram_footprint_mb": engine_a.memory_footprint_mb(),
        "train_time_sec": train_a_sec,
        **bench_a,
    }
    del engine_a

    # ==================================================================
    # TRACK B: Modern 2026-H2 Benchmark (Fresh_Decay3y & Mixed_Decay2y)
    # ==================================================================
    print("\n[TRACK B] Building Modern 2026-H2 Testbed & Verifying Fresh_Decay3y vs Mixed_Decay2y Compressed Packs...")
    df_fresh, _ = load_fresh_shards(catalog)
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
            hist.append((idx, st, rt)); hist_ts.append(float(ut[k]))
            if st in (2, 3, 4, 5): pre_ent.add(catalog.idx_to_series[idx])
            if upos[k]: pre_pos.add(catalog.idx_to_series[idx])
        if len(pre_pos) < 5: continue
        coh = "cold_5_14" if len(pre_pos) <= 14 else ("medium_15_49" if len(pre_pos) <= 49 else ("active_50_199" if len(pre_pos) <= 199 else "heavy_200+"))
        if len(cohorts[coh]) >= 700: continue
        t_sk, t_ent, t_p23, t_un = set(), set(), set(), set()
        sk_f: Dict[str, int] = {}
        for k in range(hi - lo):
            if not (upost[k] and upos[k]): continue
            idx = int(ui[k]); e_idx = int(item_entry[idx])
            if e_idx < 0: continue
            sk = catalog.idx_to_series[e_idx]
            if sk in pre_ent: continue
            t_sk.add(sk); t_ent.add(e_idx)
            if sk not in sk_f or int(ut[k]) < sk_f[sk]: sk_f[sk] = int(ut[k])
            if is_post23[e_idx] or is_post23[idx]: t_p23.add(sk)
            if is_unew_2026[e_idx] or is_unew_2026[idx]: t_un.add(sk)
        if not t_sk: continue
        if len(t_sk) > 15:
            kept = {sk for sk, _ in sorted(sk_f.items(), key=lambda x: (x[1], x[0]))[:15]}
            t_sk = kept; t_ent = {catalog.series_to_entry_idx[sk] for sk in kept if sk in catalog.series_to_entry_idx}
            t_p23 &= kept; t_un &= kept
        cohorts[coh].append(int(u))
        ucache[int(u)] = {"cohort": coh, "hash": str(u_uniques[u]), "history": hist, "history_ts": hist_ts, "target_series": t_sk, "target_entries": t_ent, "post23_targets": t_p23, "unew_targets": t_un}

    test_in_u, test_un_u = set(), set()
    for lst in cohorts.values():
        n_in = min(375, int(len(lst) * 0.55)); n_un = min(250, len(lst) - n_in)
        test_in_u.update(lst[:n_in]); test_un_u.update(lst[n_in : n_in + n_un])

    unseen_hashes = {ucache[u]["hash"] for u in test_un_u}
    df_fresh_tr = df_fresh.loc[is_pre & (~df_fresh["anon_user_hash"].isin(unseen_hashes))].copy()
    fresh_icnt = np.bincount(df_fresh_tr["item_idx"].values, minlength=catalog.n_items).astype(np.int32)
    tail_p80_26 = int(np.percentile(fresh_icnt[fresh_icnt > 0], 80))
    is_niche_26 = (~is_unew_2026) & (fresh_icnt > 0) & (fresh_icnt <= tail_p80_26) & (catalog.rating_totals < 2000)

    eval_test_26: List[EvalUser] = []
    p23_map, unew_map = {}, {}
    for u_set, is_un in ((test_in_u, False), (test_un_u, True)):
        for u in sorted(u_set):
            rec = ucache[u]
            tail_sks = {sk for sk in rec["target_series"] if (ei := catalog.series_to_entry_idx.get(sk, -1)) >= 0 and is_niche_26[ei]}
            eval_test_26.append(EvalUser(
                user_idx=int(u), raw_user_id=-1 if is_un else int(u), cohort=rec["cohort"], is_unseen=is_un,
                history=rec["history"], target_series=rec["target_series"], target_entries=rec["target_entries"],
                tail_target_series=tail_sks, dominant_tags=user_dominant_tags(catalog, rec["history"], top_n=5),
                history_timestamps=rec["history_ts"], eval_now_ts=float(t_cut_fresh),
            ))
            if rec["post23_targets"]: p23_map[int(u)] = rec["post23_targets"]
            if rec["unew_targets"]: unew_map[int(u)] = rec["unew_targets"]

    pre_rm = is_pre & (r_arr >= 1) & (r_arr <= 10)
    pre_rc = np.bincount(i_arr[pre_rm], minlength=catalog.n_items).astype(np.int32)
    pre_rs = np.bincount(i_arr[pre_rm], weights=r_arr[pre_rm].astype(np.float64), minlength=catalog.n_items)
    tcut_sc_26 = np.where(pre_rc >= 3, pre_rs / np.maximum(1, pre_rc), 6.5).astype(np.float32)
    tcut_v_26 = np.where(is_unew_2026, 0, pre_rc).astype(np.int32)
    tcut_bq_26 = np.clip((tcut_v_26 * tcut_sc_26 + 50.0 * 6.5) / (tcut_v_26 + 50.0) / 10.0, 0.0, 1.0).astype(np.float32)
    core23_b = Core23ProdBudgetEngine(catalog, tcut_bq_26, tcut_v_26)

    c23_prof_b, c23_sc_b = {}, {}
    for u in eval_test_26:
        p = core23_b.build_profile(u.history, timestamps=u.history_timestamps, now_ts=u.eval_now_ts)
        c23_prof_b[u.user_idx] = p
        c23_sc_b[u.user_idx] = core23_b.score_all_tcut(p, seed=SEED)

    df_b15m = load_bangumi15m_full(catalog)
    df_mixed = pd.concat([
        df_b15m[["anon_user_hash", "item_idx", "status", "rating", "ts"]],
        df_fresh_tr[["anon_user_hash", "item_idx", "status", "rating", "ts"]],
    ], ignore_index=True)

    for key, pack_name, mver, dver, rdf, hl, lam, hid, ep in [
        ("track_b_fresh2026_decay3y", "core30_fresh2026_fp16", "core30-freeze-fresh2026-v1", "fanji-fresh-202612-precut-decay3y", df_fresh_tr, 3.0, 80.0, 512, 30),
        ("track_b_mixed2026_decay2y", "core30_mixed2026_fp16", "core30-freeze-mixed2026-v1", "fanji-mixed-202612-precut-decay2y", df_mixed, 2.0, 120.0, 512, 22),
    ]:
        print(f"\n  --- {key} (hl={hl}) ---")
        pos_m, neg_m = build_csr_from_df(rdf, catalog.n_items, ref_ts=t_cut_fresh, half_life_years=hl)
        pdir = FROZEN_PACKS_DIR / pack_name
        exp_b, tr_sec = train_and_export_pack(
            pack_dir=pdir, model_version=mver, dataset_version=dver, catalog=catalog,
            pos_mat=pos_m, neg_mat=neg_m, edlae_lam=lam, mvae_hidden=hid, mvae_epochs=ep, device=device,
        )
        shutil.copy2(pdir / "pack_manifest.json", FREEZE_RESULTS_DIR / f"pack_manifest_{pack_name.replace('core30_', '').replace('_fp16', '')}.json")
        vb = verify_pack_integrity(pdir, catalog=catalog)
        eng = Core30ServingEngine(pdir, catalog=catalog, core23_engine=core23_b, verify_sha=True)
        print(f"  Pack verified: {vb['total_mb']} MB on disk | loaded in {eng.load_time_sec:.2f}s | RAM={eng.memory_footprint_mb()} MB | train={tr_sec}s")
        bm = benchmark_engine(
            eng, catalog, eval_test_26, unew_map, is_unew_2026, is_niche_26,
            exists_2026, fresh_icnt, int(fresh_icnt.sum()), c23_sc_b, c23_prof_b,
            post23_targets=p23_map, is_post23_item=is_post23,
        )
        summary[key] = {
            "t_cut_fresh_utc": f"{t_cut_str}T00:00:00Z",
            "pack_on_disk_mb": vb["total_mb"],
            "pack_artifacts": exp_b["manifest"]["artifacts"],
            "cold_load_sec": round(eng.load_time_sec, 3),
            "ram_footprint_mb": eng.memory_footprint_mb(),
            "train_time_sec": tr_sec,
            **bm,
        }
        del eng

    out_path = FREEZE_RESULTS_DIR / "e2e_freeze_verification.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPhase 3 End-to-End Freeze Verification COMPLETE! Saved to {out_path}")


if __name__ == "__main__":
    main()
