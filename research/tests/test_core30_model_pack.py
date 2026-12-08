"""End-to-end unit tests for frozen Core30ModelPack export, SHA-256 verification,
pure-NumPy/SciPy serving parity, bounded recall + Pareto invariants, and window-safe collector reconciliation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.catalog import Catalog, SubjectMeta
from src.core30_model_pack import (
    Core30ServingEngine,
    export_core30_model_pack,
    fit_aligned_edlae_bridge,
    verify_pack_integrity,
)
from src.p2_collector_v0 import apply_reconciliation_tombstones
from src.p2_models_advanced import ALSPlusModel, EDLAEModel, MultVAEPlusModel


def _make_synthetic_catalog(n_items: int = 80) -> Catalog:
    rng = np.random.default_rng(7)
    vecs = rng.normal(0.0, 1.0, size=(n_items, 256)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    subjects = []
    for i in range(n_items):
        sid = 1000 + i
        is_nsfw = (i == n_items - 1)
        tags = ("科幻", "日常") if i % 2 == 0 else ("恋爱", "悬疑")
        subjects.append(SubjectMeta(
            subject_id=sid,
            idx=i,
            name=f"Anime {sid}",
            name_cn=f"动画 {sid}",
            score=7.5,
            rating_total=500 if i % 3 == 0 else 5000,
            rank=i + 1,
            nsfw=is_nsfw,
            date="2026-07-01" if i >= n_items - 12 else "2020-04-01",
            platform="TV",
            episodes="12",
            tags=tags,
            content_tags=tags,
            meta_tags=(),
            creators=(),
            studio="StudioTest",
            relation_known=True,
            relation_type="standalone",
            series_key=f"series_{sid}",
            ip_key=f"ip_{sid}",
            is_mainline=True,
            entry_subject_id=sid,
            predecessor_ids=(),
            related_ids=(),
            series_member_ids=(sid,),
            bayes_quality=0.72,
        ))
    manifest = {"vectorVersion": 999999, "base": {"sha256": "synthetic-sha256-0000"}}
    return Catalog(manifest, {}, subjects, vecs)


class TestCore30ModelPackAndReconciliation(unittest.TestCase):
    def test_pack_export_integrity_parity_and_pure_numpy_serving(self) -> None:
        cat = _make_synthetic_catalog(80)
        rng = np.random.default_rng(123)
        n_u, n_i = 120, cat.n_items
        # Warm items: 0..67; Untrained new items: 68..78; NSFW: 79
        rows, cols, vals = [], [], []
        n_rows, n_cols = [], []
        for u in range(n_u):
            picked = rng.choice(68, size=14, replace=False)
            for item in picked[:12]:
                rows.append(u); cols.append(int(item)); vals.append(float(rng.choice([0.75, 0.85, 1.0, 1.25])))
            for item in picked[12:]:
                n_rows.append(u); n_cols.append(int(item))
        pos_mat = sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(n_u, n_i), dtype=np.float32)
        neg_mat = sp.csr_matrix((np.ones(len(n_rows), dtype=np.float32), (n_rows, n_cols)), shape=(n_u, n_i), dtype=np.float32)
        item_counts = np.diff(pos_mat.tocsc().indptr).astype(np.int32)

        edlae = EDLAEModel(n_items=n_i, reg_lambda=20.0, dropout_p=0.40, min_item_interactions=3, device="cpu").fit(pos_mat)
        edlae.build_compressed_variants(top_pos=20, top_neg=10, svd_rank=16, res_topk=10)
        ed_br_W = fit_aligned_edlae_bridge(edlae, cat.vectors, item_counts, reg=10.0)

        als = ALSPlusModel(n_items=n_i, factors=16, regularization=0.1, deg_reg_power=0.15, alpha=10.0, log_conf=True, iterations=4, seed=42, device="cpu").fit(pos_mat, content_vecs=cat.vectors)
        mvae = MultVAEPlusModel(n_items=n_i, hidden_dim=32, latent_dim=16, tau=0.15, epochs=4, batch_size=32, min_item_interactions=3, use_neg_channel=True, seed=42, device="cpu").fit(pos_mat, train_ui_neg=neg_mat, content_vecs=cat.vectors)

        hist = [(0, 2, 9.0), (3, 2, 8.0), (5, 3, 0.0), (10, 5, 3.0)]

        # Reference scores from PyTorch / in-memory objects
        ref_ed = edlae.score_batch([hist], mode="lowrank_sparse", neg_penalty=0.20)[0]
        ref_mv_warm, ref_mv_z = mvae.score_batch([hist], use_content_bridge=False)
        ref_als_br, ref_als_u = als.score_batch([hist], use_content_bridge=True)

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "pack_v1"
            export_core30_model_pack(
                out_dir=pdir,
                model_version="unit-test-v1",
                dataset_version="unit-ds-v1",
                catalog=cat,
                edlae=edlae,
                edlae_bridge_W=ed_br_W,
                mvae=mvae,
                als=als,
                item_train_counts=item_counts,
                hyperparams={"unit_test": True},
            )

            # 1. Integrity verification passes cleanly
            ver = verify_pack_integrity(pdir, catalog=cat)
            self.assertTrue(ver["verified"])
            self.assertGreater(ver["total_bytes"], 0)

            # 2. Pure-NumPy serving engine matches in-memory / PyTorch scores tightly (fp16 tolerance)
            engine = Core30ServingEngine(pdir, catalog=cat, verify_sha=True)
            got_ed, got_ed_br, got_ed_z = engine.score_edlae_one(hist)
            got_mv, _, got_mv_z = engine.score_multvae_one(hist)
            _, got_als_br, got_als_u = engine.score_als_one(hist)

            self.assertLess(float(np.max(np.abs(ref_ed - got_ed))), 5e-2)
            # Verify EDLAE zero-shot content bridge is algebraically aligned with lr_U (non-degenerate correlation!)
            ref_ed_br = (cat.vectors @ ed_br_W) @ got_ed_z
            self.assertLess(float(np.max(np.abs(ref_ed_br - got_ed_br))), 2e-2)
            self.assertLess(float(np.max(np.abs(ref_mv_warm[0][mvae.active_items] - got_mv[mvae.active_items]))), 8e-2)
            self.assertLess(float(np.max(np.abs(ref_mv_z[0] - got_mv_z))), 3e-2)
            self.assertLess(float(np.max(np.abs(ref_als_br[0] - got_als_br))), 5e-2)
            self.assertLess(float(np.max(np.abs(ref_als_u[0] - got_als_u))), 2e-2)

            # 3. End-to-end bounded recall + Pareto rerank + determinism + zero invariants
            is_new = np.array([i >= 68 and i < 79 for i in range(n_i)], dtype=bool)
            is_niche = np.array([i < 68 and i % 3 == 0 for i in range(n_i)], dtype=bool)
            r1, info1 = engine.recommend_one(hist, top_k=20, budget=40, is_new_item=is_new, is_niche_item=is_niche, use_pareto=True)
            r2, _ = engine.recommend_one(hist, top_k=20, budget=40, is_new_item=is_new, is_niche_item=is_niche, use_pareto=True)
            self.assertEqual(r1, r2, "Serving engine must be 100% deterministic")
            self.assertEqual(len(r1), 20)
            self.assertEqual(len(set(r1)), 20, "Zero duplicate recommendations")
            self.assertNotIn(79, r1, "NSFW item must never be recommended")
            for h_idx, _, _ in hist:
                self.assertNotIn(h_idx, r1, "Entered history item must never be recommended")
            self.assertGreaterEqual(sum(1 for i in r1 if is_new[i]), 2, "Pareto must guarantee >=2 new-item slots")
            self.assertGreaterEqual(info1["latency_ms"], 0.0)

            # 4. Tampering with a binary file MUST fail SHA-256 verification
            als_bin = pdir / "als_fp16.npz"
            als_bin.write_bytes(als_bin.read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                verify_pack_integrity(pdir, catalog=cat)

    def test_window_safe_reconciliation_tombstones(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_p = Path(td) / "shard_00000.parquet"
            rec_p = Path(td) / "reconcile_full_20261208_000000.parquet"

            # User A (uncapped, <350 rows): deleted subject 102 -> MUST be purged!
            # User B (capped, >=350 rows): item 2000 at ts=500 is older than min_rec_ts=1000 -> MUST be preserved!
            #                              item 2001 at ts=1500 is inside reconciled window & missing -> MUST be purged!
            base_rows = [
                ("aaaa000011112222", 101, 2, 8, 2000),
                ("aaaa000011112222", 102, 2, 7, 1900),  # deleted by User A
                ("bbbb000011112222", 2000, 2, 9, 500),  # older than User B's page cap window -> KEEP
                ("bbbb000011112222", 2001, 2, 8, 1500), # inside User B's window, disappeared -> PURGE
            ]
            rec_rows = [
                ("aaaa000011112222", 101, 2, 9, 2100),  # rating edited 8 -> 9
            ]
            for k in range(360):
                base_rows.append(("bbbb000011112222", 3000 + k, 2, 8, 1000 + k))
                rec_rows.append(("bbbb000011112222", 3000 + k, 2, 8, 1000 + k))

            pd.DataFrame(base_rows, columns=["anon_user_hash", "subject_id", "status", "rating", "updated_at"]).to_parquet(base_p, index=False)
            pd.DataFrame(rec_rows, columns=["anon_user_hash", "subject_id", "status", "rating", "updated_at"]).to_parquet(rec_p, index=False)

            df_m, stats = apply_reconciliation_tombstones([base_p], [rec_p])
            ua_sids = set(df_m[df_m["anon_user_hash"] == "aaaa000011112222"]["subject_id"].tolist())
            ub_sids = set(df_m[df_m["anon_user_hash"] == "bbbb000011112222"]["subject_id"].tolist())
            self.assertEqual(ua_sids, {101})
            self.assertIn(2000, ub_sids, "Older history beyond page-cap window must be preserved")
            self.assertNotIn(2001, ub_sids, "Missing item inside reconciled window must be purged")
            self.assertEqual(stats["purged_deleted_rows"], 2)


if __name__ == "__main__":
    unittest.main()
