"""Formal Core 3.0 GPU Training, Validation Gate & ModelPack v2 Exporter CLI.

Example:
  python -m fanji_rec.train \
    --snapshot-dir /path/to/snapshot \
    --shards-dir /path/to/fresh_v0/shards \
    --dataset-version fanji-fresh-202612-full \
    --model-version core30-v3.0.0-fresh202612 \
    --out-dir /path/to/output_models/core30-v3.0.0-fresh202612 \
    --snapshot-out-dir /path/to/output_snapshots/fanji-fresh-202612-full \
    --registry-dir configs
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from .catalog import Catalog
from .constants import SEED
from .models.trainers import ALSPlusModel, EDLAEModel, MultVAEPlusModel
from .pack import (
    Core30ServingEngine,
    SUPPORTED_ALGORITHMS,
    export_core30_model_pack,
    fit_aligned_edlae_bridge,
    verify_pack_integrity,
)
from .pipeline import build_versioned_dataset_snapshot


def run_serving_quality_gate(
    pack_dir: Path,
    catalog: Catalog,
    pos_mat: sp.csr_matrix,
    sample_users: int = 80,
) -> dict:
    """Verify pack SHA-256, pure-CPU reload, latency, determinism, 0-invariants, and all 6 algorithms."""
    vinfo = verify_pack_integrity(pack_dir, catalog=catalog, allow_async_catalog=True)
    engine = Core30ServingEngine(pack_dir, catalog=catalog, verify_sha=True, allow_async_catalog=True)

    rng = np.random.default_rng(SEED + 777)
    u_nnz = np.diff(pos_mat.indptr)
    eligible = np.flatnonzero((u_nnz >= 10) & (u_nnz <= 250))
    chosen_u = rng.choice(eligible, size=min(sample_users, len(eligible)), replace=False)

    lat_pareto = []
    lat_hybrid = []
    nsfw_violations = 0
    dup_series_violations = 0
    entered_leak_violations = 0
    determinism_ok = True
    algo_ok = {a: True for a in SUPPORTED_ALGORITHMS}

    for i_u, u in enumerate(chosen_u):
        s, e = pos_mat.indptr[u], pos_mat.indptr[u + 1]
        cols = pos_mat.indices[s:e]
        # Synthetic status/rating history from positive interactions
        hist = [(int(c), 2, 8.0) for c in cols]
        entered = catalog.entered_series_keys(hist)

        recs, info = engine.recommend_one(hist, top_k=20, algorithm="pareto", include_explanations=(i_u < 5))
        lat_pareto.append(info["latency_ms"])

        seen_sk: Set[str] = set()
        for r_idx in recs:
            sub = catalog.subjects[r_idx]
            if sub.nsfw:
                nsfw_violations += 1
            sk = catalog.idx_to_series[r_idx]
            if sk in seen_sk:
                dup_series_violations += 1
            seen_sk.add(sk)
            if sk in entered:
                entered_leak_violations += 1

        if i_u < 15:
            recs2, _ = engine.recommend_one(hist, top_k=20, algorithm="pareto")
            if recs != recs2:
                determinism_ok = False
        if i_u < 20:
            _, info_h = engine.recommend_one(hist, top_k=20, algorithm="hybrid")
            lat_hybrid.append(info_h["latency_ms"])
        if i_u < 5:
            for algo in SUPPORTED_ALGORITHMS:
                r_a, _ = engine.recommend_one(hist, top_k=10, algorithm=algo, include_explanations=True)
                if len(r_a) == 0:
                    algo_ok[algo] = False

    # Similar-items smoke check (both warm and zero-shot cold anime)
    warm_idx = int(engine.ed_active[0])
    cold_candidates = np.flatnonzero(catalog.non_nsfw_mask & (engine.item_train_counts == 0))
    sim_warm, _ = engine.similar_items(int(catalog.subjects[warm_idx].subject_id), top_k=10)
    sim_cold_ok = True
    if len(cold_candidates) > 0:
        cold_sid = int(catalog.subjects[int(cold_candidates[0])].subject_id)
        sim_cold, sim_cold_meta = engine.similar_items(cold_sid, top_k=10)
        sim_cold_ok = len(sim_cold) == 10 and bool(sim_cold_meta["queryIsZeroShotBridge"])

    lp = np.array(lat_pareto, dtype=np.float64)
    lh = np.array(lat_hybrid, dtype=np.float64) if lat_hybrid else lp
    gate_passed = (
        vinfo["verified"]
        and vinfo["total_mb"] <= 80.0
        and engine.load_time_sec <= 2.0
        and engine.memory_footprint_mb() <= 300.0
        and nsfw_violations == 0
        and dup_series_violations == 0
        and entered_leak_violations == 0
        and determinism_ok
        and all(algo_ok.values())
        and len(sim_warm) == 10
        and sim_cold_ok
    )
    return {
        "gate_passed": bool(gate_passed),
        "pack_format": vinfo["pack_format"],
        "pack_disk_mb": vinfo["total_mb"],
        "cold_load_sec": round(engine.load_time_sec, 3),
        "ram_footprint_mb": engine.memory_footprint_mb(),
        "pareto_cold_cpu_p50_ms": round(float(np.percentile(lp, 50)), 2),
        "pareto_cold_cpu_p95_ms": round(float(np.percentile(lp, 95)), 2),
        "hybrid_cold_cpu_p50_ms": round(float(np.percentile(lh, 50)), 2),
        "determinism_passed": determinism_ok,
        "invariants": {
            "nsfw_violations": nsfw_violations,
            "dup_series_violations": dup_series_violations,
            "entered_leak_violations": entered_leak_violations,
        },
        "all_6_algorithms_ok": algo_ok,
        "similar_items_warm_and_cold_bridge_ok": len(sim_warm) == 10 and sim_cold_ok,
        "compatibility_report": engine.compatibility_report,
    }


def _update_json_registry(path: Path, key: str, entry: dict) -> None:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {"schema_version": 1, "active": "", "entries": {}}
    data.setdefault("entries", {})[key] = entry
    data["active"] = key
    data["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train formal Fanji Recommendation Core 3.0 ModelPack v2")
    parser.add_argument("--snapshot-dir", type=Path, required=True, help="EmbeddingGemma 256D snapshot directory")
    parser.add_argument("--shards-dir", type=Path, required=True, help="Anonymous interaction shards directory")
    parser.add_argument("--dataset-version", type=str, required=True)
    parser.add_argument("--model-version", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for Core30ModelPack v2")
    parser.add_argument("--snapshot-out-dir", type=Path, required=True, help="Output directory for versioned dataset snapshot")
    parser.add_argument("--half-life", type=float, default=3.0)
    parser.add_argument("--edlae-lambda", type=float, default=80.0)
    parser.add_argument("--edlae-dropout", type=float, default=0.60)
    parser.add_argument("--mvae-hidden", type=int, default=512)
    parser.add_argument("--mvae-epochs", type=int, default=30)
    parser.add_argument("--als-factors", type=int, default=128)
    parser.add_argument("--als-iterations", type=int, default=14)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--registry-dir", type=Path, default=None, help="Optional configs/ directory to update registries")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"=== Fanji Core 3.0 Formal Training ({args.model_version}) on device={device} ===")

    t_all = time.perf_counter()
    catalog = Catalog.load(args.snapshot_dir)
    print(f"[1/4] Loaded Catalog v{catalog.vector_version} ({catalog.n_items:,} anime, non-NSFW={int(catalog.non_nsfw_mask.sum()):,})")

    ds_manifest, pos_mat, neg_mat = build_versioned_dataset_snapshot(
        shards_dir_or_paths=args.shards_dir,
        catalog=catalog,
        out_dir=args.snapshot_out_dir,
        dataset_version=args.dataset_version,
        min_user_interactions=3,
        time_decay_half_life_years=args.half_life,
    )
    print(
        f"[2/4] Built Dataset {ds_manifest.dataset_version}: users={ds_manifest.n_users:,}, "
        f"pos_nnz={pos_mat.nnz:,}, neg_nnz={neg_mat.nnz:,}, active_items>=5={ds_manifest.n_active_items_ge5:,}, "
        f"recent_2y_cov={ds_manifest.recent_2y_item_coverage:.4f}"
    )

    t_tr = time.perf_counter()
    item_counts = np.diff(pos_mat.tocsc().indptr).astype(np.int32)

    edlae = EDLAEModel(
        n_items=catalog.n_items,
        reg_lambda=args.edlae_lambda,
        dropout_p=args.edlae_dropout,
        min_item_interactions=5,
        device=device,
    ).fit(pos_mat)
    ed_comp = edlae.build_compressed_variants(svd_rank=192, res_topk=80)
    ed_bridge_W = fit_aligned_edlae_bridge(edlae, catalog.vectors, item_counts, reg=30.0)
    print(f"  - EDLAE Compact trained in {edlae.train_time_sec:.1f}s | {ed_comp}")

    als = ALSPlusModel(
        n_items=catalog.n_items,
        factors=args.als_factors,
        regularization=0.10,
        deg_reg_power=0.15,
        alpha=18.0,
        log_conf=True,
        iterations=args.als_iterations,
        seed=SEED,
        device=device,
    ).fit(pos_mat, content_vecs=catalog.vectors)
    print(f"  - ALS++ trained in {als.train_time_sec:.1f}s (factors={args.als_factors})")

    mvae = MultVAEPlusModel(
        n_items=catalog.n_items,
        hidden_dim=args.mvae_hidden,
        latent_dim=256,
        tau=0.12,
        epochs=args.mvae_epochs,
        use_neg_channel=(neg_mat.nnz > 1000),
        seed=SEED,
        device=device,
    ).fit(pos_mat, train_ui_neg=neg_mat, content_vecs=catalog.vectors)
    print(f"  - Mult-VAE++ trained in {mvae.train_time_sec:.1f}s (hidden={args.mvae_hidden}, epochs={args.mvae_epochs})")

    train_sec = round(time.perf_counter() - t_tr, 2)
    hp = {
        "edlae": {
            "reg_lambda": args.edlae_lambda,
            "dropout_p": args.edlae_dropout,
            "min_item_interactions": 5,
            "svd_rank": 192,
            "res_topk": 80,
            "bridge_reg": 30.0,
        },
        "multvae_plus": {
            "hidden_dim": args.mvae_hidden,
            "latent_dim": 256,
            "tau": 0.12,
            "epochs": args.mvae_epochs,
            "use_neg_channel": bool(neg_mat.nnz > 1000),
            "bridge_reg": 20.0,
        },
        "als_plus": {
            "factors": args.als_factors,
            "regularization": 0.10,
            "deg_reg_power": 0.15,
            "alpha": 18.0,
            "log_conf": True,
            "iterations": args.als_iterations,
            "bridge_reg": 20.0,
        },
        "dataset_summary": {
            "n_users": ds_manifest.n_users,
            "mapped_non_nsfw_rows": ds_manifest.mapped_non_nsfw_rows,
            "pos_interactions": int(pos_mat.nnz),
            "neg_interactions": int(neg_mat.nnz),
            "n_active_items_ge5": ds_manifest.n_active_items_ge5,
            "recent_2y_item_coverage": ds_manifest.recent_2y_item_coverage,
            "time_window_min_utc": ds_manifest.time_window_min_utc,
            "time_window_max_utc": ds_manifest.time_window_max_utc,
            "half_life_years": args.half_life,
        },
    }

    manifest = export_core30_model_pack(
        out_dir=args.out_dir,
        model_version=args.model_version,
        dataset_version=args.dataset_version,
        catalog=catalog,
        edlae=edlae,
        edlae_bridge_W=ed_bridge_W,
        mvae=mvae,
        als=als,
        item_train_counts=item_counts,
        hyperparams=hp,
    )
    del edlae, als, mvae
    if device == "cuda":
        torch.cuda.empty_cache()

    print(f"[3/4] Exported Core30ModelPack v2 to {args.out_dir} in {train_sec:.1f}s. Running pure-CPU serving quality gate...")
    gate = run_serving_quality_gate(args.out_dir, catalog, pos_mat)
    gate["train_time_sec"] = train_sec
    gate["total_pipeline_sec"] = round(time.perf_counter() - t_all, 2)

    # Persist validation metrics & gate result into pack_manifest.json
    manifest.validation_metrics = gate
    manifest.quality_gate_passed = bool(gate["gate_passed"])
    (args.out_dir / "pack_manifest.json").write_text(
        json.dumps(asdict(manifest), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[4/4] Serving Quality Gate: passed={gate['gate_passed']} | disk={gate['pack_disk_mb']}MB | load={gate['cold_load_sec']}s | RAM={gate['ram_footprint_mb']}MB | Pareto p50={gate['pareto_cold_cpu_p50_ms']}ms")

    if args.registry_dir is not None:
        reg_dir = Path(args.registry_dir)
        _update_json_registry(reg_dir / "dataset_registry.json", ds_manifest.dataset_version, asdict(ds_manifest))
        _update_json_registry(reg_dir / "model_registry.json", manifest.model_version, asdict(manifest))
        (reg_dir / f"pack_manifest_{args.model_version}.json").write_text(
            json.dumps(asdict(manifest), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Updated registries in {reg_dir}")

    if not gate["gate_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
