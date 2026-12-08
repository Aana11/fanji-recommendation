"""Unit tests for Phase 2 self-maintained Bangumi v0 API collector & resumable incremental pipeline."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.p2_collector_v0 import TokenBucket, fetch_one_user, init_db, parse_iso_ts
from src.pipeline_v3 import anonymize_user_id


class TestPhase2Collector(unittest.TestCase):
    def test_parse_iso_ts_and_anonymization_boundary(self) -> None:
        ts = parse_iso_ts("2026-05-12T08:30:00+08:00")
        self.assertGreater(ts, 1_700_000_000)
        self.assertEqual(parse_iso_ts(""), 0)

        h1 = anonymize_user_id("123456", "salt-a")
        h2 = anonymize_user_id("123456", "salt-a")
        h3 = anonymize_user_id("123456", "salt-b")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertEqual(len(h1), 16)
        self.assertNotIn("123456", h1)

    def test_sqlite_wal_state_and_incremental_early_stop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "state.sqlite3"
            conn = init_db(db_path)
            conn.execute("INSERT INTO user_queue(user_key, source_stratum) VALUES (?, ?)", ("u_test", "post2023_new"))
            conn.commit()
            row = conn.execute("SELECT status, seen_max_ts FROM user_queue WHERE user_key='u_test'").fetchone()
            self.assertEqual(row, ("pending", 0))
            conn.close()

        # Simulate 2-page API where incremental seen_max_ts stops immediately on page 0 item 2!
        page0 = {
            "total": 120,
            "data": [
                {"subject_id": 1001, "type": 2, "rate": 9, "updated_at": "2026-10-10T00:00:00Z"},
                {"subject_id": 9999, "type": 2, "rate": 8, "updated_at": "2026-10-09T00:00:00Z"},  # NSFW -> filtered
                {"subject_id": 1002, "type": 3, "rate": 7, "updated_at": "2026-09-01T00:00:00Z"},  # <= seen_max_ts -> STOP!
                {"subject_id": 1003, "type": 2, "rate": 8, "updated_at": "2026-08-01T00:00:00Z"},
            ],
        }
        seen_ts = parse_iso_ts("2026-09-01T00:00:00Z")
        limiter = TokenBucket(rate_per_sec=1000.0)
        calls = []

        def fake_get(url, lim, timeout=15.0, max_retries=4):
            calls.append(url)
            return 200, json.dumps(page0).encode("utf-8")

        with mock.patch("src.p2_collector_v0.http_get_polite", side_effect=fake_get):
            uk, st, total_a, new_max, rows = fetch_one_user(
                user_key="u_test",
                seen_max_ts=seen_ts,
                salt="unit-salt",
                non_nsfw_ids={1001, 1002, 1003},
                limiter=limiter,
                max_pages=4,
                min_valid_items=5,
            )

        self.assertEqual(uk, "u_test")
        self.assertEqual(st, "done_valid")
        self.assertEqual(total_a, 120)
        self.assertEqual(len(calls), 1, "Incremental mode must stop on page 0 without fetching page 1")
        self.assertEqual(len(rows), 1, "Only the 1 non-NSFW item strictly newer than seen_max_ts should be returned")
        self.assertEqual(rows[0][1], 1001)
        self.assertEqual(new_max, parse_iso_ts("2026-10-10T00:00:00Z"))


if __name__ == "__main__":
    unittest.main()
