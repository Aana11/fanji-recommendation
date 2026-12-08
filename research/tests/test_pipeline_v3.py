"""Automated verification tests for Recommendation Core 3.0 reusable dataset pipeline."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.catalog import Catalog
from src.pipeline_v3 import (
    anonymize_user_id,
    build_versioned_dataset_snapshot,
    compute_preference_weights,
    file_sha256,
)


class PipelineV3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = Catalog.load()

    def test_anonymize_is_salted_deterministic_and_irreversible(self) -> None:
        h1 = anonymize_user_id("alice_123", "salt_a")
        h2 = anonymize_user_id("alice_123", "salt_a")
        h3 = anonymize_user_id("alice_123", "salt_b")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertEqual(len(h1), 16)
        self.assertNotIn("alice", h1)

    def test_preference_weights_and_time_decay(self) -> None:
        st = np.array([2, 2, 2, 5, 1], dtype=np.int8)  # collect10, collect0, collect3, dropped, wish
        rt = np.array([10, 0, 3, 2, 0], dtype=np.int8)
        ts = np.array([1700000000, 1700000000, 1700000000, 1700000000, 1700000000 - int(3 * 365.25 * 86400)], dtype=np.int64)
        w = compute_preference_weights(st, rt, ts, half_life_years=3.0)
        self.assertAlmostEqual(float(w[0]), 1.50, places=4)
        self.assertAlmostEqual(float(w[1]), 0.85, places=4)
        self.assertEqual(float(w[2]), 0.0)  # low-rated collect excluded from positive CF signal
        self.assertEqual(float(w[3]), 0.0)  # dropped excluded
        self.assertAlmostEqual(float(w[4]), 0.35 * 0.5, places=3)  # 3-year decay = 0.5x

    def test_incremental_merge_dedup_and_nsfw_exclusion(self) -> None:
        non_nsfw_ids = [s.subject_id for s in self.catalog.subjects if not s.nsfw][:5]
        nsfw_id = next(s.subject_id for s in self.catalog.subjects if s.nsfw)
        u1 = anonymize_user_id("u1", "test_salt")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            shard1 = tmp_p / "base.csv"
            shard2 = tmp_p / "delta.csv"
            # Base shard: user u1 rates item0=6 at t=1000, item1=9, item2=8, and one NSFW item
            pd.DataFrame([
                {"anon_user_hash": u1, "subject_id": non_nsfw_ids[0], "status": 2, "rating": 6, "updated_at": 1000},
                {"anon_user_hash": u1, "subject_id": non_nsfw_ids[1], "status": 2, "rating": 9, "updated_at": 1000},
                {"anon_user_hash": u1, "subject_id": non_nsfw_ids[2], "status": 2, "rating": 8, "updated_at": 1000},
                {"anon_user_hash": u1, "subject_id": nsfw_id, "status": 2, "rating": 10, "updated_at": 1000},
                {"anon_user_hash": u1, "subject_id": 999999999, "status": 2, "rating": 10, "updated_at": 1000},
            ]).to_csv(shard1, index=False)

            # Delta shard updates item0 from rating=6 to rating=10 at t=2000 and adds item3
            pd.DataFrame([
                {"anon_user_hash": u1, "subject_id": non_nsfw_ids[0], "status": 2, "rating": 10, "updated_at": 2000},
                {"anon_user_hash": u1, "subject_id": non_nsfw_ids[3], "status": 3, "rating": 0, "updated_at": 2000},
            ]).to_csv(shard2, index=False)

            out_dir = tmp_p / "snapshot_v1"
            manifest = build_versioned_dataset_snapshot(
                [shard1, shard2], self.catalog, out_dir, dataset_version="test-v1", min_user_interactions=3, time_decay_half_life_years=None
            )
            self.assertEqual(manifest.raw_rows, 7)
            self.assertEqual(manifest.dedup_rows, 6)  # item0 deduplicated!
            self.assertEqual(manifest.mapped_non_nsfw_rows, 4)  # NSFW + unknown ID excluded!
            self.assertEqual(manifest.n_users, 1)

            mat = sp.load_npz(out_dir / "train_ui.npz").tocsr()
            self.assertEqual(mat.nnz, 4)
            # item0 updated to rating=10 -> weight=1.50 (not old 0.35!)
            idx0 = self.catalog.id_to_idx[non_nsfw_ids[0]]
            self.assertAlmostEqual(float(mat[0, idx0]), 1.50, places=4)
            # Verify SHA-256 recorded in manifest matches actual file
            sz, sha = file_sha256(out_dir / "train_ui.npz")
            self.assertEqual(manifest.artifacts["train_ui.npz"]["sha256"], sha)
            self.assertEqual(manifest.artifacts["train_ui.npz"]["bytes"], sz)
            self.assertTrue((out_dir / "dataset_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
