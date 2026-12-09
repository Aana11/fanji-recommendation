"""Comprehensive unit & HTTP API integration tests for User Interest Similarity & Retrieval.

Verifies:
  1. Unified Sparse (ID-only) vs Rich (status/rating/timestamp/negatives) normalization & NSFW/private filtering
  2. All 7 representation modes (hybrid/cf/semantic/edlae/multvae/als/legacy576), calibration, and ranking separation
  3. Exact incremental profile updates (upsert/remove) parity vs full rebuild + serialization round-trip
  4. Model/catalog version compatibility detection & automatic ledger rebuild across hot-reload
  5. Evidence-backed explanations (shared favorites, zero-overlap cross-anime bridges, rating agreement & clashes)
  6. Similar-user retrieval index (UserProfileIndex) & untrained new-item cold-start fallback
  7. End-to-end HTTP endpoints (/users/modes, /users/profile, /users/profile/update, /users/compare, /users/similar,
     and anonymous signed similarity_vote feedback).
"""
from __future__ import annotations

import gzip
import json
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from fanji_rec.catalog import Catalog
from fanji_rec.pack import Core30ServingEngine
from fanji_rec.serving import ctl
from fanji_rec.serving.server import EngineRuntime, make_http_handler
from fanji_rec.user_similarity import (
    ManagedUserIndex,
    ProfileVersionMismatchError,
    USER_SIM_ALGO_VERSION,
    USER_SIM_MODES,
    USER_SIM_SCHEMA_VERSION,
    UserProfileIndex,
    UserSimilarityEngine,
    UserTasteProfile,
    normalize_user_records,
)

from tests.test_core30_v2_and_serving import _train_tiny_v2_pack, _write_synthetic_snapshot


class TestUserSimilarityEngineAndAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="fanji_usersim_test_"))
        self.sids = list(range(100, 185))  # 85 subjects (184 = NSFW)
        self.snap_dir = _write_synthetic_snapshot(self.tmp / "snap_v1", self.sids, vector_version=1001, nsfw_sids={184})
        self.catalog = Catalog.load(self.snap_dir)
        self.state_dir = self.tmp / "state"
        self.pack_dir = self.state_dir / "models" / "core30-sim-v1"
        _train_tiny_v2_pack(self.catalog, self.pack_dir, "core30-sim-v1")
        self.engine = Core30ServingEngine(self.pack_dir, catalog=self.catalog, verify_sha=True)
        self.sim = UserSimilarityEngine(self.engine)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sparse_and_rich_normalization_and_cross_mode_compare(self) -> None:
        # Cluster 0 items: 100..119; Cluster 1 items: 120..139; Cluster 2 items: 140..159
        rich_a = [
            {"subjectId": 100, "status": 2, "rating": 10, "updatedAt": 1700000100},
            {"subjectId": 101, "status": 2, "rating": 9, "updatedAt": 1700000200},
            {"subjectId": 102, "status": 2, "rating": 9, "updatedAt": 1700000300},
            {"subjectId": 103, "status": 3, "rating": 8, "updatedAt": 1700000400},
            {"subjectId": 104, "status": 2, "rating": 9, "updatedAt": 1700000500},
            {"subjectId": 105, "status": 2, "rating": 8, "updatedAt": 1700000600},
            {"subjectId": 140, "status": 5, "rating": 3, "updatedAt": 1700000700},  # Dropped negative
            {"subjectId": 184, "status": 2, "rating": 10},                         # NSFW -> ignored
            {"subjectId": 106, "status": 2, "rating": 9, "private": True},         # Private -> ignored
        ]
        norm_a = normalize_user_records(self.catalog, collections=rich_a)
        self.assertEqual(norm_a.input_mode, "rich_history")
        self.assertTrue(norm_a.has_ratings and norm_a.has_statuses and norm_a.has_timestamps and norm_a.has_negatives)
        self.assertEqual(len(norm_a.records), 7)  # 184 NSFW and 106 private excluded

        # Sparse ID-only user in same cluster 0 (disjoint items from rich_a!)
        sparse_same_cluster = [107, 108, 109, 110, 111, 112, 184]
        norm_sp = normalize_user_records(self.catalog, subject_ids=sparse_same_cluster)
        self.assertEqual(norm_sp.input_mode, "sparse_ids")
        self.assertFalse(norm_sp.has_ratings)
        self.assertEqual(len(norm_sp.records), 6)

        # Rich user in opposite cluster 1 (plus rating clash on 100!)
        rich_other = [
            {"subjectId": 120, "status": 2, "rating": 10},
            {"subjectId": 121, "status": 2, "rating": 9},
            {"subjectId": 122, "status": 2, "rating": 9},
            {"subjectId": 123, "status": 2, "rating": 9},
            {"subjectId": 124, "status": 2, "rating": 8},
            {"subjectId": 125, "status": 2, "rating": 9},
            {"subjectId": 100, "status": 5, "rating": 3},  # Clash with user A's 10!
        ]

        pa = self.sim.build_profile(collections=rich_a)
        pb_same = self.sim.build_profile(subject_ids=sparse_same_cluster)
        pc_other = self.sim.build_profile(collections=rich_other)

        cmp_same = self.sim.compare_profiles(pa, pb_same, mode="hybrid")
        cmp_other = self.sim.compare_profiles(pa, pc_other, mode="hybrid")

        self.assertEqual(cmp_same["pairInputMode"], "rich_vs_sparse")
        self.assertEqual(cmp_other["pairInputMode"], "rich_vs_rich")
        # Same-cluster cross-mode pair must score higher than opposite-cluster pair
        self.assertGreater(cmp_same["rawCosine"], cmp_other["rawCosine"])
        self.assertGreaterEqual(cmp_same["score"], 0.0)
        self.assertLessEqual(cmp_same["score"], 100.0)
        self.assertEqual(set(cmp_same["channels"].keys()) >= set(USER_SIM_MODES), True)

        # Disjoint same-cluster pair should still produce cross-anime bridges!
        self.assertEqual(cmp_same["explanation"]["directOverlap"]["sharedSeriesCount"], 0)
        self.assertGreater(len(cmp_same["explanation"]["crossAnimeBridges"]), 0)

        # Opposite user clashed on subject 100 -> must surface in ratingClashes!
        clash_ids = [c["subjectId"] for c in cmp_other["explanation"]["divergences"]["ratingClashes"]]
        self.assertIn(100, clash_ids)

    def test_incremental_update_exact_parity_and_serialization_roundtrip(self) -> None:
        base_cols = [
            {"subjectId": 100, "status": 2, "rating": 9, "updatedAt": 1700000100},
            {"subjectId": 101, "status": 2, "rating": 8, "updatedAt": 1700000200},
            {"subjectId": 102, "status": 3, "rating": 0, "updatedAt": 1700000300},
            {"subjectId": 103, "status": 2, "rating": 9, "updatedAt": 1700000400},
            {"subjectId": 104, "status": 2, "rating": 8, "updatedAt": 1700000500},
        ]
        now_fixed = 1710000000.0
        p0 = self.sim.build_profile(collections=base_cols, now_ts=now_fixed)

        # Round-trip compact fp16 serialization -> deserialization
        serialized = p0.to_dict(include_vectors=True, include_incremental_state=True, compact_fp16=True)
        self.assertEqual(serialized["profileSchemaVersion"], USER_SIM_SCHEMA_VERSION)
        self.assertEqual(serialized["profileAlgoVersion"], USER_SIM_ALGO_VERSION)
        self.assertEqual(serialized["vectorEncoding"], "fp16_b64")
        p0_rt = UserTasteProfile.from_dict(serialized)
        self.assertGreater(float(np.dot(p0.fused_vec, p0_rt.fused_vec)), 0.999)

        # Apply incremental mutation: update 102 rating, add 105 & 106, remove 104
        p1_inc, meta = self.sim.update_profile(
            p0_rt,
            upsert=[
                {"subjectId": 102, "status": 2, "rating": 10, "updatedAt": 1700000900},
                {"subjectId": 105, "status": 2, "rating": 9, "updatedAt": 1700001000},
                {"subjectId": 106, "status": 2, "rating": 9, "updatedAt": 1700001100},
            ],
            remove_subject_ids=[104],
            now_ts=now_fixed,
        )
        self.assertEqual(meta["removedCount"], 1)
        self.assertEqual(meta["upsertedCount"], 3)
        self.assertEqual(p1_inc.matched_count, 6)

        # Must match a fresh full rebuild identically!
        expected_cols = [
            {"subjectId": 100, "status": 2, "rating": 9, "updatedAt": 1700000100},
            {"subjectId": 101, "status": 2, "rating": 8, "updatedAt": 1700000200},
            {"subjectId": 102, "status": 2, "rating": 10, "updatedAt": 1700000900},
            {"subjectId": 103, "status": 2, "rating": 9, "updatedAt": 1700000400},
            {"subjectId": 105, "status": 2, "rating": 9, "updatedAt": 1700001000},
            {"subjectId": 106, "status": 2, "rating": 9, "updatedAt": 1700001100},
        ]
        p1_full = self.sim.build_profile(collections=expected_cols, now_ts=now_fixed)
        self.assertAlmostEqual(float(np.dot(p1_inc.fused_vec, p1_full.fused_vec)), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(p1_inc.fused_vec - p1_full.fused_vec)), 0.0, places=5)

    def test_untrained_new_anime_only_user_fallback_and_index_retrieval(self) -> None:
        # Items 168..182 are completely untrained in _train_tiny_v2_pack (warm_n=65 -> 100..164)
        new_only_u1 = [168, 169, 170, 171]
        new_only_u2 = [168, 169, 172, 173]
        other_u = [120, 121, 122, 123, 124, 125]

        p1 = self.sim.build_profile(subject_ids=new_only_u1)
        p2 = self.sim.build_profile(subject_ids=new_only_u2)
        p3 = self.sim.build_profile(subject_ids=other_u)

        # Untrained user must have warm_coverage == 0 and adaptive semantic weight boosted!
        self.assertEqual(p1.warm_coverage, 0.0)
        self.assertGreater(p1.effective_weights["semantic"], 0.40)
        self.assertGreater(float(np.linalg.norm(p1.fused_vec)), 0.99)

        idx = UserProfileIndex(self.sim)
        idx.upsert("u2_new", p2, display_name="New Fan 2")
        idx.upsert("u3_other", p3, display_name="Cluster 1 Fan")
        for mode in USER_SIM_MODES:
            res, meta = idx.query(p1, top_k=5, mode=mode)
            self.assertEqual(len(res), 2)
            self.assertEqual(meta["poolSize"], 2)
        res_h, _ = idx.query(p1, top_k=5, mode="hybrid")
        self.assertEqual(res_h[0]["candidateId"], "u2_new")

    def test_http_user_similarity_endpoints_and_feedback_and_version_upgrade(self) -> None:
        ctl.cmd_activate(self.state_dir, "core30-sim-v1", self.snap_dir, None)
        runtime = EngineRuntime(catalog_dir=self.snap_dir, state_dir=self.state_dir)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(runtime))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"

            def req_json(method: str, path: str, body: dict | None = None):
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {"Origin": "https://aana11.github.io", "Content-Type": "application/json"} if data else {"Origin": "https://aana11.github.io"}
                r = urllib.request.Request(base + path, data=data, headers=headers, method=method)
                with urllib.request.urlopen(r, timeout=10.0) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            # 1. GET /users/modes & /status telemetry
            st, modes = req_json("GET", "/recommend/v3/users/modes")
            self.assertEqual(st, 200)
            self.assertEqual(modes["modelVersion"], "core30-sim-v1")
            self.assertEqual(len(modes["modes"]), len(USER_SIM_MODES))

            st, status = req_json("GET", "/recommend/v3/status")
            self.assertEqual(st, 200)
            self.assertIn("userSimilarity", status)

            # 2. POST /users/profile (rich) + POST /users/profile/update
            cols_a = [{"subjectId": s, "status": 2, "rating": 9} for s in (100, 101, 102, 103, 104, 105)]
            st, prof_res = req_json("POST", "/recommend/v3/users/profile", {"collections": cols_a})
            self.assertEqual(st, 200)
            prof_a_dict = prof_res["profile"]
            self.assertEqual(prof_a_dict["summary"]["inputMode"], "rich_history")

            st, upd_res = req_json("POST", "/recommend/v3/users/profile/update", {
                "profile": prof_a_dict,
                "upsert": [{"subjectId": 106, "status": 2, "rating": 10}],
                "removeSubjectIds": [105],
            })
            self.assertEqual(st, 200)
            self.assertEqual(upd_res["update"]["upsertedCount"], 1)
            self.assertEqual(upd_res["update"]["removedCount"], 1)
            self.assertFalse(upd_res["update"]["rebuiltForVersionUpgrade"])

            # 3. POST /users/compare (prebuilt rich profile vs sparse subjectIds!)
            st, cmp_res = req_json("POST", "/recommend/v3/users/compare", {
                "userA": {"profile": upd_res["profile"], "displayName": "Alice"},
                "userB": {"subjectIds": [100, 101, 107, 108, 109, 110], "displayName": "Bob"},
                "mode": "hybrid",
                "feedbackSource": "web",
            })
            self.assertEqual(st, 200)
            self.assertEqual(cmp_res["pairInputMode"], "rich_vs_sparse")
            self.assertIn("similarityFeedbackToken", cmp_res)
            self.assertGreaterEqual(len(cmp_res["explanation"]["sharedFavorites"]), 2)

            # 4. POST /feedback (similarity_vote) + verify stats
            sim_tok = cmp_res["similarityFeedbackToken"]
            st, fb_res = req_json("POST", "/recommend/v3/feedback", {
                "kind": "similarity_vote",
                "similarityFeedbackToken": sim_tok,
                "vote": "very_accurate",
            })
            self.assertEqual(st, 200)
            self.assertEqual(fb_res["vote"], "very_accurate")
            self.assertEqual(fb_res["stats"]["totalSimilarityVotes"], 1)
            self.assertEqual(fb_res["stats"]["similarityBySource"]["web"]["hybrid"]["very_accurate"], 1)
            self.assertEqual(fb_res["stats"]["similarityByPairMode"]["rich_vs_sparse"]["very_accurate"], 1)

            # Tampered token rejected
            with self.assertRaises(urllib.error.HTTPError) as bad_fb:
                req_json("POST", "/recommend/v3/feedback", {
                    "kind": "similarity_vote",
                    "similarityFeedbackToken": "bad.token",
                    "vote": "accurate",
                })
            self.assertEqual(bad_fb.exception.code, 400)
            bad_fb.exception.close()

            # 5. POST /users/similar (candidate pool retrieval)
            st, ret_res = req_json("POST", "/recommend/v3/users/similar", {
                "queryUser": {"collections": cols_a, "displayName": "Query"},
                "candidates": [
                    {"id": "peer_close", "displayName": "Close Peer", "subjectIds": [101, 102, 107, 108, 109, 110]},
                    {"id": "peer_far", "displayName": "Far Peer", "collections": [{"subjectId": s, "status": 2, "rating": 9} for s in (120, 121, 122, 123, 124, 125)]},
                ],
                "mode": "hybrid",
                "topK": 5,
                "feedbackSource": "web",
            })
            self.assertEqual(st, 200)
            self.assertEqual(len(ret_res["items"]), 2)
            self.assertEqual(ret_res["items"][0]["candidateId"], "peer_close")
            self.assertIn("similarityFeedbackToken", ret_res["items"][0])

            # 6. Model version hot-reload -> old profile automatically detected & rebuilt on update/compare!
            next_pack = self.state_dir / "models" / "core30-sim-v2"
            shutil.copytree(self.pack_dir, next_pack)
            mpath = next_pack / "pack_manifest.json"
            m = json.loads(mpath.read_text(encoding="utf-8"))
            m["model_version"] = "core30-sim-v2"
            mpath.write_text(json.dumps(m), encoding="utf-8")
            ctl.cmd_activate(self.state_dir, "core30-sim-v2", self.snap_dir, None)
            self.assertTrue(runtime.reload(force=False)["reloaded"])

            st, upg_res = req_json("POST", "/recommend/v3/users/profile/update", {
                "profile": prof_a_dict,
                "upsert": [{"subjectId": 107, "status": 2, "rating": 9}],
            })
            self.assertEqual(st, 200)
            self.assertEqual(upg_res["profile"]["modelVersion"], "core30-sim-v2")
            self.assertTrue(upg_res["update"]["rebuiltForVersionUpgrade"])
            self.assertEqual(upg_res["update"]["versionCheckBefore"]["status"], "model_version_mismatch")

            # 7. Vector-only stale profile (no ledger) MUST be rejected with 409 unless explicit semantic fallback!
            stale_no_ledger = dict(prof_a_dict)
            stale_no_ledger.pop("incrementalState", None)
            with self.assertRaises(urllib.error.HTTPError) as ver_err:
                req_json("POST", "/recommend/v3/users/compare", {
                    "userA": {"profile": stale_no_ledger},
                    "userB": {"subjectIds": [100, 101, 102, 103]},
                    "mode": "hybrid",
                })
            self.assertEqual(ver_err.exception.code, 409)
            ver_err.exception.close()

            st, fb_sem = req_json("POST", "/recommend/v3/users/compare", {
                "userA": {"profile": stale_no_ledger},
                "userB": {"subjectIds": [100, 101, 102, 103]},
                "mode": "hybrid",
                "allowSemanticFallbackOnVersionMismatch": True,
            })
            self.assertEqual(st, 200)
            self.assertEqual(fb_sem["mode"], "semantic")
            self.assertTrue(fb_sem["versionCompatibility"]["semanticFallbackUsed"])
            self.assertIn("MODEL_VERSION_MISMATCH_SEMANTIC_FALLBACK", fb_sem["warnings"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_low_sample_shrinkage_and_full_history_no_2000_cap(self) -> None:
        # 1. Low-sample Empirical Bayes shrinkage prevents 2-item false-high spikes!
        p_tiny_a = self.sim.build_profile(subject_ids=[100, 101])
        p_tiny_b = self.sim.build_profile(subject_ids=[100, 101])
        cmp_tiny = self.sim.compare_profiles(p_tiny_a, p_tiny_b, mode="hybrid")
        self.assertEqual(cmp_tiny["reliability"], "very_low")
        self.assertIn("VERY_LOW_SAMPLE_SIZE", cmp_tiny["warnings"])
        self.assertLess(cmp_tiny["shrinkageFactor"], 0.55)
        self.assertLess(cmp_tiny["calibratedCosine"], cmp_tiny["rawCosine"])
        self.assertIn("scoreSemantics", cmp_tiny)

        # 2. Full history beyond 2,000 items (no 2,000-item truncation!) + compact row input
        big_sids = list(range(1000, 3600))  # 2,600 subjects (> 2,000!)
        big_snap = _write_synthetic_snapshot(self.tmp / "snap_big", big_sids, vector_version=4004)
        big_cat = Catalog.load(big_snap)
        compact_rows = [[sid, 2, 8.0, 1700000000 + i] for i, sid in enumerate(big_sids)]
        norm = normalize_user_records(big_cat, collections=compact_rows)
        self.assertEqual(len(norm.records), 2600)
        self.assertFalse(norm.truncated_by_input_cap)

    def test_managed_persistent_user_index_over_64_users_delta_restart_and_security(self) -> None:
        ctl.cmd_activate(self.state_dir, "core30-sim-v1", self.snap_dir, None)
        runtime = EngineRuntime(catalog_dir=self.snap_dir, state_dir=self.state_dir)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(runtime))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"

            def req(method: str, path: str, body: dict | None = None, extra_headers: dict | None = None, use_gzip: bool = False):
                hdrs = dict(extra_headers or {})
                data = None
                if body is not None:
                    raw = json.dumps(body).encode("utf-8")
                    if use_gzip:
                        data = gzip.compress(raw)
                        hdrs["Content-Encoding"] = "gzip"
                    else:
                        data = raw
                    hdrs["Content-Type"] = "application/json"
                r = urllib.request.Request(base + path, data=data, headers=hdrs, method=method)
                with urllib.request.urlopen(r, timeout=15.0) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            # 1. Proxied external request (X-Real-IP present) MUST be blocked from index mutations (403)
            with self.assertRaises(urllib.error.HTTPError) as forbidden:
                req("POST", "/recommend/v3/users/index/upsert",
                    {"namespace": "fanji", "userId": "u1", "subjectIds": [100, 101, 102]},
                    extra_headers={"X-Real-IP": "203.0.113.10"})
            self.assertEqual(forbidden.exception.code, 403)
            forbidden.exception.close()

            # 2. Batch index 95 users (> old 64-candidate cap!) using gzip request body + compact rows
            batch_items = []
            for u_i in range(95):
                cluster = u_i % 3
                sids = [100 + cluster * 20 + ((u_i + j) % 15) for j in range(8)]
                batch_items.append({
                    "userId": f"fanji_u_{u_i:03d}",
                    "displayName": f"User {u_i}",
                    "collections": [[s, 2, 9, 1700000000 + j] for j, s in enumerate(sids)],
                })
            st, b_res = req("POST", "/recommend/v3/users/index/batch", {"namespace": "fanji", "items": batch_items}, use_gzip=True)
            self.assertEqual(st, 200)
            self.assertEqual(b_res["upsertedCount"], 95)
            self.assertEqual(b_res["index"]["namespaces"]["fanji"]["count"], 95)

            # 3. Single delta incremental upsert on already-indexed user
            st, d_res = req("POST", "/recommend/v3/users/index/upsert", {
                "namespace": "fanji",
                "userId": "fanji_u_000",
                "upsert": [[115, 2, 10, 1700009999]],
                "removeSubjectIds": [100],
            })
            self.assertEqual(st, 200)
            self.assertIsNotNone(d_res["update"])
            self.assertEqual(d_res["update"]["upsertedCount"], 1)

            # 4. Query full persistent index by queryUserId (zero re-encoding, >64 pool!)
            st, q_res = req("POST", "/recommend/v3/users/similar", {
                "indexNamespace": "fanji",
                "queryUserId": "fanji_u_000",
                "mode": "hybrid",
                "topK": 15,
            })
            self.assertEqual(st, 200)
            self.assertEqual(q_res["meta"]["poolSize"], 94)  # 95 minus self
            self.assertEqual(len(q_res["items"]), 15)
            self.assertNotIn("fanji_u_000", [x["candidateId"] for x in q_res["items"]])

            # 5. Delete 5 users in O(1) swap-remove & verify count
            st, del_res = req("POST", "/recommend/v3/users/index/delete", {
                "namespace": "fanji",
                "userIds": ["fanji_u_090", "fanji_u_091", "fanji_u_092", "fanji_u_093", "fanji_u_094"],
            })
            self.assertEqual(st, 200)
            self.assertEqual(del_res["removedCount"], 5)
            self.assertEqual(del_res["index"]["namespaces"]["fanji"]["count"], 90)
        finally:
            srv.shutdown()
            srv.server_close()

        # 6. Restart persistence + automatic stale rebuild on new model pack hot-reload!
        restarted = EngineRuntime(catalog_dir=self.snap_dir, state_dir=self.state_dir)
        st_idx = restarted.user_index.status(restarted.user_sim_engine())
        self.assertEqual(st_idx["namespaces"]["fanji"]["count"], 90)
        self.assertEqual(st_idx["namespaces"]["fanji"]["exactVersionCount"], 90)

        next_pack = self.state_dir / "models" / "core30-sim-v2"
        shutil.copytree(self.pack_dir, next_pack)
        mpath = next_pack / "pack_manifest.json"
        m = json.loads(mpath.read_text(encoding="utf-8"))
        m["model_version"] = "core30-sim-v2"
        mpath.write_text(json.dumps(m), encoding="utf-8")
        ctl.cmd_activate(self.state_dir, "core30-sim-v2", self.snap_dir, None)
        self.assertTrue(restarted.reload(force=False)["reloaded"])
        st_after = restarted.user_index.status(restarted.user_sim_engine())
        self.assertEqual(st_after["namespaces"]["fanji"]["count"], 90)
        self.assertEqual(st_after["namespaces"]["fanji"]["staleModelCount"], 0)
        self.assertEqual(st_after["namespaces"]["fanji"]["exactVersionCount"], 90)


if __name__ == "__main__":
    unittest.main()
