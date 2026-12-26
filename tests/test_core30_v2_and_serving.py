"""Comprehensive tests for Fanji Recommendation Core 3.0 v2:
  1. Async catalog compatibility (brand-new unseen anime added, old anime dropped/NSFW, indices shifted)
  2. All 6 serving algorithms (pareto/hybrid/edlae/multvae/als/core23), explanations, similar items
  3. SHA-256 tamper rejection, atomic activation & rollback via ctl.py
  4. Full HTTP API server contract (/health, /status, /recommend, /compare, /blind, /similar, /feedback, CORS)
  5. Pure-stdlib collector .jsonl.gz shard round-trip & boundary audit
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import tarfile
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
import scipy.sparse as sp

from fanji_rec.catalog import Catalog, SubjectMeta
from fanji_rec.collector import TokenBucket, anonymize_user_id, cmd_audit_boundary, init_db
from fanji_rec.constants import DIMENSION, PACK_FORMAT_V2
from fanji_rec.models.trainers import ALSPlusModel, EDLAEModel, MultVAEPlusModel
from fanji_rec.pack import (
    Core30ServingEngine,
    SUPPORTED_ALGORITHMS,
    export_core30_model_pack,
    fit_aligned_edlae_bridge,
    verify_pack_integrity,
)
from fanji_rec.pipeline import build_versioned_dataset_snapshot
from fanji_rec.serving import ctl
from fanji_rec.serving.bgm_proxy import fetch_public_user_collections
from fanji_rec.serving.server import CoverLookup, EngineRuntime, make_http_handler


def _write_synthetic_snapshot(
    dest_dir: Path,
    subject_ids: list[int],
    vector_version: int,
    seed: int = 100,
    nsfw_sids: set[int] | None = None,
    omit_nsfw: bool = False,
) -> Path:
    """Create a valid SHA-256 verified EmbeddingGemma 256D snapshot tar.gz + manifest."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    nsfw_sids = nsfw_sids or set()
    sids = sorted(subject_ids)
    n = len(sids)
    # Deterministic per-subject_id unit vectors so adding/removing subjects preserves vectors of existing IDs
    vecs = np.zeros((n, DIMENSION), dtype=np.float32)
    lines = []
    tags_pool = [["科幻", "悬疑", "剧情"], ["日常", "治愈", "音乐"], ["奇幻", "冒险", "热血"], ["恋爱", "校园", "青春"]]
    studios = ["Kyoto Animation", "MAPPA", "Madhouse", "CloverWorks"]
    for i, sid in enumerate(sids):
        rng = np.random.default_rng(seed + sid * 17)
        v = rng.normal(0.0, 1.0, size=(DIMENSION,)).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-12
        vecs[i] = v
        rec = {
            "subjectId": sid,
            "name": f"Anime {sid}",
            "nameCn": f"测试动画 {sid}",
            "score": round(6.5 + (sid % 25) * 0.1, 1),
            "ratingTotal": 200 + (sid % 50) * 120,
            "rank": 500 + i,
            "nsfw": sid in nsfw_sids,
            "date": "2026-10-01" if sid >= 5000 else "2022-04-01",
            "platform": "TV",
            "episodes": "12",
            "tags": tags_pool[sid % len(tags_pool)],
            "metaTags": [],
            "staff": {"动画制作": studios[sid % len(studios)]},
            "relationKnown": True,
            "relationType": "entry",
            "graphVersion": "a" * 64,
            "seriesKey": f"series:{sid}",
            "ipKey": f"ip:{sid}",
            "isMainline": True,
            "entrySubjectId": sid,
            "predecessorIds": [],
            "relatedIds": [],
            "seriesMemberIds": [sid],
        }
        if sid in (148, 149):
            rec.update(seriesKey="series:148", entrySubjectId=148, seriesMemberIds=[148, 149])
            if sid == 149:
                rec.update(predecessorIds=[148], relationType="sequel")
        if omit_nsfw:
            del rec["nsfw"]
        lines.append(json.dumps(rec, ensure_ascii=False))

    subj_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    dtype = np.dtype([("id", "<u4"), ("vector", "<f4", (DIMENSION,))])
    packed = np.zeros(n, dtype=dtype)
    packed["id"] = np.array(sids, dtype=np.uint32)
    packed["vector"] = vecs
    vec_bytes = packed.tobytes()

    pack_info = {
        "schemaVersion": 1,
        "dimension": DIMENSION,
        "embeddingVersion": "embeddinggemma-300m-q8_0:test",
        "vectorVersion": vector_version,
        "vectorsSha256": hashlib.sha256(vec_bytes).hexdigest(),
        "subjectsSha256": hashlib.sha256(subj_bytes).hexdigest(),
    }
    pack_bytes = json.dumps(pack_info).encode("utf-8")

    base_path = dest_dir / "anime" / "base" / str(vector_version)
    base_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(base_path, "w:gz") as tf:
        for fname, raw in (("pack.json", pack_bytes), ("vectors.bin", vec_bytes), ("subjects.jsonl", subj_bytes)):
            ti = tarfile.TarInfo(name=fname)
            ti.size = len(raw)
            tf.addfile(ti, fileobj=__import__("io").BytesIO(raw))

    base_sha = hashlib.sha256(base_path.read_bytes()).hexdigest()
    manifest = {
        "schemaVersion": 1,
        "baseVersion": vector_version,
        "vectorVersion": vector_version,
        "dimension": DIMENSION,
        "model": "google/embeddinggemma-300m",
        "modelSha256": "test-gemma-sha256",
        "embeddingVersion": "embeddinggemma-300m-q8_0:test",
        "generatedAt": int(time.time() * 1000),
        "complete": True,
        "base": {"bytes": base_path.stat().st_size, "recordCount": n, "sha256": base_sha, "url": f"/anime/base/{vector_version}"},
        "source": {"archiveRevision": f"dump-test-{vector_version}.zip"},
    }
    (dest_dir / "manifest").write_text(json.dumps(manifest), encoding="utf-8")
    return dest_dir


def _train_tiny_v2_pack(catalog: Catalog, pack_dir: Path, model_version: str) -> None:
    rng = np.random.default_rng(42)
    n_u, n_i = 90, catalog.n_items
    warm_n = min(65, n_i)
    rows, cols, vals = [], [], []
    n_rows, n_cols, n_vals = [], [], []
    for u in range(n_u):
        cluster = u % 3
        chosen = rng.choice(np.arange(cluster * 20, min(warm_n, cluster * 20 + 25)), size=12, replace=False)
        for c in chosen:
            rows.append(u); cols.append(int(c)); vals.append(float(rng.uniform(0.7, 1.5)))
        n_rows.append(u); n_cols.append(int((cluster * 20 + 40) % warm_n)); n_vals.append(1.0)
    pos = sp.csr_matrix((vals, (rows, cols)), shape=(n_u, n_i), dtype=np.float32)
    neg = sp.csr_matrix((n_vals, (n_rows, n_cols)), shape=(n_u, n_i), dtype=np.float32)
    counts = np.diff(pos.tocsc().indptr).astype(np.int32)

    edlae = EDLAEModel(n_i, reg_lambda=10.0, dropout_p=0.5, min_item_interactions=3, device="cpu").fit(pos)
    edlae.build_compressed_variants(svd_rank=16, res_topk=10)
    ed_br = fit_aligned_edlae_bridge(edlae, catalog.vectors, counts, reg=10.0)
    als = ALSPlusModel(n_i, factors=16, iterations=4, device="cpu").fit(pos, content_vecs=catalog.vectors)
    mvae = MultVAEPlusModel(n_i, hidden_dim=32, latent_dim=16, epochs=4, batch_size=32, min_item_interactions=3, device="cpu").fit(
        pos, train_ui_neg=neg, content_vecs=catalog.vectors
    )
    export_core30_model_pack(
        out_dir=pack_dir,
        model_version=model_version,
        dataset_version="test-ds-v1",
        catalog=catalog,
        edlae=edlae,
        edlae_bridge_W=ed_br,
        mvae=mvae,
        als=als,
        item_train_counts=counts,
        hyperparams={"test": True},
    )


class TestCore30V2AndServing(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="fanji_rec_test_"))
        self.sids_v1 = list(range(100, 185))  # 85 subjects
        self.snap_v1 = _write_synthetic_snapshot(self.tmp / "snap_v1", self.sids_v1, vector_version=1001, nsfw_sids={184})
        self.cat_v1 = Catalog.load(self.snap_v1)
        self.state_dir = self.tmp / "state"
        self.pack_v1 = self.state_dir / "models" / "core30-test-v1"
        _train_tiny_v2_pack(self.cat_v1, self.pack_v1, "core30-test-v1")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_async_catalog_compatibility_and_zero_shot_new_items(self) -> None:
        # Simulate a future Archive update:
        #  - Removes 5 old subjects (100..104) -> shifts ALL array indices!
        #  - Marks subject 110 newly NSFW!
        #  - Adds 20 brand-new unseen seasonal anime (5001..5020)!
        sids_v2 = [s for s in self.sids_v1 if s >= 105] + list(range(5001, 5021))
        snap_v2 = _write_synthetic_snapshot(self.tmp / "snap_v2", sids_v2, vector_version=2002, nsfw_sids={110, 184})
        cat_v2 = Catalog.load(snap_v2)

        # Must load pack trained on v1 against newer catalog v2 cleanly!
        engine = Core30ServingEngine(self.pack_v1, catalog=cat_v2, verify_sha=True, allow_async_catalog=True)
        rep = engine.compatibility_report
        self.assertEqual(rep["pack_format"], PACK_FORMAT_V2)
        self.assertFalse(rep["exact_catalog_match"])
        self.assertGreater(rep["trained_active_items_dropped"], 0)
        self.assertGreaterEqual(rep["zero_shot_bridged_items"], 20)

        # Build user history in v2 index space
        hist = [(cat_v2.id_to_idx[sid], 2, 9.0) for sid in (106, 107, 108, 109, 112, 113, 114, 115)]
        for algo in SUPPORTED_ALGORITHMS:
            recs, info = engine.recommend_one(hist, top_k=15, algorithm=algo, include_explanations=True)
            self.assertGreater(len(recs), 0, f"Empty recs for {algo}")
            for idx in recs:
                sub = cat_v2.subjects[idx]
                self.assertFalse(sub.nsfw, f"NSFW leak in {algo}: {sub.subject_id}")
                self.assertNotEqual(sub.subject_id, 110)
            self.assertIn(recs[0], info["explanations"])

        # Brand-new unseen anime 5005 must work via zero-shot bridge in similar_items!
        sims, meta = engine.similar_items(5005, top_k=8, mode="hybrid")
        self.assertEqual(len(sims), 8)
        self.assertTrue(meta["queryIsZeroShotBridge"])

    def test_missing_catalog_sensitivity_is_not_treated_as_safe(self) -> None:
        bad = _write_synthetic_snapshot(self.tmp / "missing_flag", [105], vector_version=9, omit_nsfw=True)
        with self.assertRaisesRegex(ValueError, "nsfw"):
            Catalog.load(bad)

    def test_tamper_detection_and_ctl_rollback(self) -> None:
        # Activate v1, then install v2, activate v2, then rollback to v1
        res1 = ctl.cmd_activate(self.state_dir, "core30-test-v1", self.snap_v1, None)
        self.assertEqual(res1["activated"], "core30-test-v1")

        pack_v2 = self.state_dir / "models" / "core30-test-v2"
        shutil.copytree(self.pack_v1, pack_v2)
        m = json.loads((pack_v2 / "pack_manifest.json").read_text(encoding="utf-8"))
        m["model_version"] = "core30-test-v2"
        (pack_v2 / "pack_manifest.json").write_text(json.dumps(m), encoding="utf-8")

        res2 = ctl.cmd_activate(self.state_dir, "core30-test-v2", self.snap_v1, None)
        self.assertEqual(res2["activated"], "core30-test-v2")
        self.assertEqual(res2["previous"], "core30-test-v1")

        rb = ctl.cmd_rollback(self.state_dir, self.snap_v1, None)
        self.assertEqual(rb["activated"], "core30-test-v1")

        # Tamper with artifact bytes -> verify_pack_integrity MUST raise ValueError
        bad_dir = self.tmp / "tampered"
        shutil.copytree(self.pack_v1, bad_dir)
        with (bad_dir / "als_fp16.npz").open("ab") as f:
            f.write(b"CORRUPT")
        with self.assertRaises(ValueError):
            verify_pack_integrity(bad_dir, catalog=self.cat_v1)

    def test_cover_lookup_excludes_unavailable_subjects(self) -> None:
        path = self.state_dir / "covers.sqlite"
        source = "https://lain.bgm.tv/r/200/pic/cover/l/ab/cd/149.jpg"
        db = sqlite3.connect(path)
        try:
            db.execute("CREATE TABLE subjects(id INTEGER, status TEXT, active_path TEXT, source TEXT)")
            db.executemany("INSERT INTO subjects VALUES(?,?,?,?)", [
                (149, "ready", "v1/covers/a.jpg", source),
                (150, "ready", "v1/covers/b.jpg", "https://example.com/b.jpg"),
                (151, "revoked", "v1/covers/c.jpg", source),
                (152, "missing", "", source),
            ])
            db.commit()
        finally:
            db.close()
        lookup = CoverLookup(path)
        self.assertEqual(lookup.lookup([149, 150, 151, 152]),
                         {149: 'https://images.junmeng.work/v1/covers/a.jpg',
                          150: 'https://images.junmeng.work/v1/covers/b.jpg'})

    def test_http_serving_api_and_hot_reload(self) -> None:
        ctl.cmd_activate(self.state_dir, "core30-test-v1", self.snap_v1, None)
        runtime = EngineRuntime(catalog_dir=self.snap_v1, state_dir=self.state_dir)
        sensitive = runtime.format_subject_card(self.cat_v1.subjects[self.cat_v1.id_to_idx[184]], "secret.jpg")
        self.assertIs(sensitive["nsfw"], True)
        self.assertEqual(sensitive["coverUrl"], "")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(runtime))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            def req_json(method: str, path: str, body: dict | None = None, origin: str = "https://aana11.github.io"):
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {"Origin": origin, "Content-Type": "application/json"} if data else {"Origin": origin}
                r = urllib.request.Request(base + path, data=data, headers=headers, method=method)
                with urllib.request.urlopen(r, timeout=10.0) as resp:
                    return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))

            st, hdrs, health = req_json("GET", "/recommend/v3/health")
            self.assertEqual(st, 200)
            self.assertTrue(health["ok"])
            self.assertEqual(hdrs.get("Access-Control-Allow-Origin"), "https://aana11.github.io")

            st, _, status = req_json("GET", "/recommend/v3/status")
            self.assertEqual(st, 200)
            self.assertEqual(status["model"]["modelVersion"], "core30-test-v1")

            st, _, search = req_json("GET", "/recommend/v3/catalog/search?q=105")
            self.assertEqual(st, 200)
            self.assertEqual(search["items"][0]["subjectId"], 105)

            cols = [{"subjectId": sid, "status": 2, "rating": 9} for sid in (105, 106, 107, 108, 109, 111, 112)]
            st, _, rec = req_json("POST", "/recommend/v3/recommend", {"collections": cols, "algorithm": "pareto", "topK": 10})
            self.assertEqual(st, 200)
            self.assertEqual(len(rec["items"]), 10)
            self.assertIn("explanation", rec["items"][0])

            self.assertEqual(rec["items"][0]["episodes"], "12")
            self.assertEqual(rec["items"][0]["graphVersion"], "a" * 64)
            st, _, cmp_res = req_json("POST", "/recommend/v3/compare", {"collections": cols, "topK": 10})
            self.assertEqual(st, 200)
            self.assertEqual(set(cmp_res["results"].keys()), set(SUPPORTED_ALGORITHMS))
            self.assertEqual(
                [{k: v for k, v in card.items() if k != "feedbackToken"} for card in rec["items"]],
                [{k: v for k, v in card.items() if k != "feedbackToken"}
                 for card in cmp_res["results"]["pareto"]["items"]],
            )
            collected = {row["subjectId"] for row in cols}
            for result in cmp_res["results"].values():
                for card in result["items"]:
                    self.assertIs(card["nsfw"], False)
                ids = [card["subjectId"] for card in result["items"]]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertFalse(collected.intersection(ids))
            _, _, mixed = req_json("POST", "/recommend/v3/recommend",
                                   {"collections": cols, "discoveryBatch": 0})
            self.assertEqual(mixed["discoveryBatch"], 0)
            _, _, next_page = req_json("POST", "/recommend/v3/recommend",
                                       {"collections": cols, "discoveryBatch": 1})
            self.assertEqual(next_page["discoveryBatch"], 1)
            self.assertTrue(next_page["items"])
            tokens = [item["feedbackToken"] for item in mixed["items"]]
            self.assertEqual(len(tokens), 20)
            arms = [runtime.feedback.verify(t)[5][3] for t in tokens]
            self.assertEqual(arms[:3], ["match"] * 3)
            self.assertEqual(arms.count("edge"), 1)
            self.assertEqual(arms.count("outside"), 1)
            _, _, seen = req_json("POST", "/feedback", {"kind": "card_visible", "feedbackTokens": tokens})
            self.assertEqual(seen["accepted"], 20)
            action = {"kind": "card_action", "feedbackToken": tokens[0], "action": "wish"}
            with self.assertRaises(urllib.error.HTTPError) as disabled:
                req_json("POST", "/feedback", action)
            self.assertEqual(disabled.exception.code, 400)
            disabled.exception.close()
            req_json("POST", "/feedback", {"kind": "card_visible", "feedbackTokens": tokens[:1],
                                          "eligible": True, "positions": [1]})
            self.assertEqual(req_json("POST", "/feedback", action)[2], {"accepted": True})
            for extra in ({"user": "unexpected"}, {"collections": []}, {"action": "unknown"},
                          {"feedbackToken": tokens[0] + "x"}):
                with self.assertRaises(urllib.error.HTTPError) as invalid:
                    req_json("POST", "/feedback", {**action, **extra})
                self.assertEqual(invalid.exception.code, 400)
                invalid.exception.close()
            client_token = rec["items"][0]["feedbackToken"]
            web_token = cmp_res["results"]["pareto"]["items"][0]["feedbackToken"]
            self.assertNotEqual(client_token, web_token)
            with self.assertRaises(urllib.error.HTTPError) as legacy_empty:
                req_json("POST", "/recommend/v3/recommend", {"collections": []})
            self.assertEqual(legacy_empty.exception.code, 422)
            legacy_empty.exception.close()
            st, headers, cold = req_json("POST", "/recommend/v3/recommend", {"collections": [], "allowColdStart": True})
            self.assertEqual(st, 200)
            self.assertEqual(headers["Cache-Control"], "no-store")
            self.assertTrue(cold["userProfile"]["coldStart"])
            self.assertEqual(cold["userProfile"]["matchedAnimeCount"], 0)
            self.assertEqual(len(cold["items"]), 20)
            overflow = cold["items"][0]["subjectId"]
            unmapped_600 = [{"subjectId": 900000 + i, "status": 2} for i in range(600)]
            _, _, unmapped_only = req_json("POST", "/recommend/v3/recommend",
                                           {"collections": unmapped_600, "allowColdStart": True})
            self.assertTrue(unmapped_only["userProfile"]["coldStart"])
            self.assertEqual(unmapped_only["userProfile"]["matchedAnimeCount"], 0)
            excess = unmapped_600 + [{"subjectId": overflow, "status": 1}]
            _, _, filtered = req_json("POST", "/recommend/v3/recommend",
                                      {"collections": excess, "allowColdStart": True})
            self.assertFalse(filtered["userProfile"]["coldStart"])
            self.assertEqual(filtered["userProfile"]["matchedAnimeCount"], 1)
            self.assertNotIn(overflow, [card["subjectId"] for card in filtered["items"]])

            # Beyond-cap valid overflow items must still be excluded from recommendations.
            cap_cols = [
                {"subjectId": sid, "status": 2, "rating": 9, "updatedAt": 1700001000 + i}
                for i, sid in enumerate((105, 106, 107, 108, 109))
            ]
            cap_cols.append({"subjectId": overflow, "status": 1, "updatedAt": 1700000001})
            with patch("fanji_rec.serving.server.MAX_PROFILE_COLLECTIONS", 5):
                _, _, capped = req_json("POST", "/recommend/v3/recommend",
                                        {"collections": cap_cols, "allowColdStart": True})
            self.assertEqual(capped["userProfile"]["matchedAnimeCount"], 5)
            self.assertNotIn(overflow, [card["subjectId"] for card in capped["items"]])
            cover = "https://lain.bgm.tv/r/200/pic/cover/l/ab/cd/149.jpg"
            with patch.object(runtime.cover_lookup, "lookup", return_value={149: cover}) as lookup:
                st, _, continuation = req_json("GET", "/recommend/v3/catalog/continuations")
                self.assertEqual(continuation["items"][0]["coverUrl"], cover)
                self.assertEqual(req_json("GET", "/catalog/continuations")[2], continuation)
                lookup.assert_called_once_with([149])
            self.assertEqual(st, 200)
            self.assertEqual([card["subjectId"] for card in continuation["items"]], [149])
            self.assertIs(continuation["items"][0]["nsfw"], False)
            self.assertEqual(continuation["items"][0]["predecessorIds"], [148])

            st, _, blind = req_json("POST", "/recommend/v3/blind", {"collections": cols, "topK": 8})
            self.assertEqual(st, 200)
            self.assertIn("blindToken", blind)

            st, _, fb = req_json("POST", "/recommend/v3/feedback", {"kind": "blind_vote", "blindToken": blind["blindToken"], "winner": "a"})
            self.assertEqual(st, 200)
            self.assertTrue(fb["recorded"])
            self.assertIn("revealed", fb)
            self.assertEqual(fb["stats"]["totalBlindVotes"], 1)
            _, _, repeat_blind = req_json("POST", "/recommend/v3/feedback",
                                          {"kind": "blind_vote", "blindToken": blind["blindToken"], "winner": "b"})
            self.assertEqual(repeat_blind["stats"]["totalBlindVotes"], 1)
            self.assertNotIn("feedbackToken", blind["listA"][0])

            st, _, sim = req_json("GET", "/recommend/v3/similar?subjectId=105&topK=6")
            self.assertEqual(st, 200)
            self.assertEqual(len(sim["items"]), 6)
            for response in (rec, cold, continuation, sim):
                self.assertEqual(response["cardSchemaVersion"], 1)
            for card in sim["items"]:
                self.assertIs(card["nsfw"], False)
            _, _, sim_web = req_json("GET", "/recommend/v3/similar?subjectId=105&mode=cf&topK=6&feedbackSource=web")
            similar_claim = runtime.feedback.verify(sim_web["items"][0]["feedbackToken"])
            self.assertEqual(similar_claim[1:5], ("core30-test-v1", "similar_cf", sim_web["items"][0]["subjectId"], "web"))

            # Live hot-reload test when catalog directory updates in place!
            sids_v2 = self.sids_v1 + [5099]
            _write_synthetic_snapshot(self.snap_v1, sids_v2, vector_version=3003, nsfw_sids={184})
            rel = runtime.reload(force=False)
            self.assertTrue(rel["reloaded"])
            self.assertEqual(rel["catalogVectorVersion"], 3003)
            st, _, sim_new = req_json("GET", "/recommend/v3/similar?subjectId=5099&topK=5")
            self.assertEqual(st, 200)
            self.assertTrue(sim_new["query"]["isZeroShotBridge"])
            self.assertEqual(sim_new["catalogVectorVersion"], 3003)
            _, _, reloaded_continuation = req_json("GET", "/recommend/v3/catalog/continuations")
            self.assertEqual(reloaded_continuation["catalogVectorVersion"], 3003)
            self.assertEqual(reloaded_continuation["items"], [dict(continuation["items"][0], coverUrl="")])

            next_pack = self.state_dir / "models" / "core30-test-next"
            shutil.copytree(self.pack_v1, next_pack)
            manifest_path = next_pack / "pack_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["model_version"] = "core30-test-next"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            ctl.cmd_activate(self.state_dir, "core30-test-next", self.snap_v1, None)
            self.assertTrue(runtime.reload(force=False)["reloaded"])
            _, _, updated = req_json("POST", "/recommend/v3/recommend", {"collections": cols, "topK": 10})
            self.assertEqual(updated["modelVersion"], "core30-test-next")
            self.assertEqual(updated["catalogVectorVersion"], 3003)
            self.assertEqual(rec["modelVersion"], "core30-test-v1")

            # Old cards retain their generating model across hot reload and opening the database again.
            runtime.feedback = type(runtime.feedback)(runtime.state_dir / "feedback.sqlite3")
            path = "/recommend/v3/feedback"
            for token, vote in ((client_token, "very_accurate"), (client_token, "very_accurate"),
                                (client_token, "neutral"), (web_token, "interested")):
                _, _, result = req_json("POST", path, {"kind": "card_vote", "feedbackToken": token, "vote": vote})
                self.assertEqual(result, {"vote": vote})
            _, _, selected = req_json("POST", path, {"kind": "card_status", "feedbackTokens": [client_token, web_token]})
            self.assertEqual(selected["votes"], {"0": "neutral", "1": "interested"})
            _, _, stats = req_json("GET", path + "/stats")
            self.assertEqual(stats["totalCardVotes"], 2)
            self.assertEqual(stats["totalBlindVotes"], 1)
            self.assertEqual(stats["cardBySource"]["client"]["pareto"]["neutral"], 1)
            self.assertEqual(stats["cardBySource"]["web"]["pareto"]["interested"], 1)
            self.assertEqual(stats["cardBySource"]["all"]["pareto"]["very_accurate"], 0)
            self.assertEqual({row["modelVersion"] for row in stats["cardByModel"]}, {"core30-test-v1"})
            with self.assertRaises(urllib.error.HTTPError) as bad_token:
                req_json("POST", path, {"kind": "card_vote", "feedbackToken": "invalid.token", "vote": "neutral"})
            self.assertEqual(bad_token.exception.code, 400)
            bad_token.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_public_proxy_reads_beyond_the_model_cap_and_omits_private_rows(self) -> None:
        def upstream(url, _limiter, **_options):
            offset = parse_qs(urlsplit(url).query).get("offset")
            if offset is None:
                return 200, b'{"nickname":"fixture"}'
            start = int(offset[0])
            items = [{"subject_id": i + 1, "type": 2, "private": i == 3}
                     for i in range(start, min(start + 100, 702))]
            return 200, json.dumps({"total": 702, "data": items}).encode()

        limiter = TokenBucket(rate_per_sec=6)
        with patch("fanji_rec.serving.bgm_proxy.http_get_polite", side_effect=upstream):
            code, complete = fetch_public_user_collections("fixture", limiter)
            self.assertEqual(code, 200)
            self.assertFalse(complete["truncated"])
            self.assertEqual(complete["fetchedCount"], 701)
            self.assertEqual(complete["collections"][-1]["subjectId"], 702)
            self.assertNotIn(4, {item["subjectId"] for item in complete["collections"]})
            _, partial = fetch_public_user_collections("fixture", limiter, max_pages=6)
            self.assertTrue(partial["truncated"])

    def test_collector_jsonl_gz_roundtrip_and_boundary_audit(self) -> None:
        cdir = self.tmp / "collector"
        (cdir / "shards").mkdir(parents=True, exist_ok=True)
        (cdir / "catalog_whitelist.json").write_text(
            json.dumps({"vectorVersion": 1001, "nonNsfwIds": [s for s in self.sids_v1 if s != 184]}),
            encoding="utf-8",
        )
        salt = "test-salt-123"
        (cdir / "local_anon_salt.txt").write_text(salt, encoding="utf-8")
        conn = init_db(cdir / "collector_state.sqlite3")
        users = ["alice_test", "bob_test", "carol_test"]
        for uk in users:
            conn.execute(
                "INSERT INTO user_queue(user_key, source_stratum, status, total_anime, fetched_rows, seen_max_ts, last_crawled_at, full_reconciled_at) VALUES(?,?,?,?,?,?,?,?)",
                (uk, "post2023_new", "done_valid", 10, 5, 1700000000, 1700000000, 1700000000),
            )
        conn.commit()
        conn.close()

        with gzip.open(cdir / "shards" / "shard_00000.jsonl.gz", "wt", encoding="utf-8") as f:
            for uk in users:
                h = anonymize_user_id(uk, salt)
                for sid in (100, 101, 102, 103, 104):
                    f.write(json.dumps([h, sid, 2, 9, 1700000000]) + "\n")

        report = cmd_audit_boundary(cdir, manifest_url="https://unused")
        self.assertTrue(report["boundary_audit_passed"])
        self.assertEqual(report["invariants"]["raw_user_key_leak_count"], 0)
        self.assertEqual(report["invariants"]["nsfw_or_unmapped_rows"], 0)

        # Feed the exact same .jsonl.gz shards into pipeline.py snapshot builder!
        ds_manifest, pos_mat, _ = build_versioned_dataset_snapshot(
            cdir / "shards", self.cat_v1, self.tmp / "ds_out", "test-jsonl-snap"
        )
        self.assertEqual(ds_manifest.n_users, 3)
        self.assertEqual(pos_mat.nnz, 15)

    def test_relative_recency_vectorization_and_timestamp_guardrails(self) -> None:
        from fanji_rec.scoring import normalize_timestamp_sec, relative_recency, build_user_vector
        from fanji_rec.serving.server import SAMPLE_PERSONAS, _build_history_from_collections

        now_s = 1798070400.0
        now_ms = now_s * 1000.0
        year = 365.25 * 86400.0

        # 1. Timestamp unit normalization & edge cases
        self.assertEqual(normalize_timestamp_sec(0), 0.0)
        self.assertEqual(normalize_timestamp_sec(-5), 0.0)
        self.assertEqual(normalize_timestamp_sec(float("nan")), 0.0)
        self.assertEqual(normalize_timestamp_sec(float("inf")), 0.0)
        self.assertEqual(normalize_timestamp_sec(1e16), 0.0)
        self.assertAlmostEqual(normalize_timestamp_sec(now_s), now_s, places=6)
        self.assertAlmostEqual(normalize_timestamp_sec(now_ms), now_s, places=6)

        # 2. Exact decay math (1y half-life, 0.5 floor), ms/s equivalence, invalid/future stay 1.0
        ts_sec = [now_s - year * 2.0, now_s, 0.0, float("nan"), now_s + 86400.0]
        ts_ms = [t * 1000.0 if (np.isfinite(t) and t > 0.0) else t for t in ts_sec]
        r_sec = relative_recency(len(ts_sec), ts_sec, now_s, 1.0, 0.50)
        r_ms = relative_recency(len(ts_ms), ts_ms, now_s, 1.0, 0.50)
        r_both_ms = relative_recency(len(ts_ms), ts_ms, now_ms, 1.0, 0.50)
        self.assertIsNotNone(r_sec)
        self.assertAlmostEqual(float(r_sec[0]), 0.50 + 0.50 * 0.25, places=6)
        self.assertEqual(float(r_sec[1]), 1.0)
        self.assertEqual(float(r_sec[2]), 1.0)
        self.assertEqual(float(r_sec[3]), 1.0)
        self.assertEqual(float(r_sec[4]), 1.0)
        np.testing.assert_allclose(r_sec, r_ms, atol=1e-6)
        np.testing.assert_allclose(r_sec, r_both_ms, atol=1e-6)

        # Dormant user with single old item stays at 1.0
        self.assertTrue(np.all(relative_recency(1, [now_s - 5 * year], now_s, 1.0, 0.50) == 1.0))
        self.assertIsNone(relative_recency(3, [0.0, 0.0, 0.0], now_s, 1.0, 0.50))
        self.assertIsNone(relative_recency(3, [now_s - 10, now_s - 5, now_s], now_s, 0.0, 0.50))

        # Negative records unaffected by recency helper in build_user_vector
        hist_neg = [(0, 2, 8.0), (1, 5, 2.0), (2, 2, 9.0)]
        r_h = relative_recency(len(hist_neg), [now_s - 2 * year, now_s - 2 * year, now_s], now_s, 1.0, 0.50)
        ix_b, w_b = build_user_vector(self.cat_v1.n_items, hist_neg)
        ix_r, w_r = build_user_vector(self.cat_v1.n_items, hist_neg, recency=r_h)
        np.testing.assert_array_equal(ix_b, ix_r)
        self.assertAlmostEqual(float(w_r[0]), float(w_b[0]) * float(r_h[0]), places=6)
        self.assertAlmostEqual(float(w_r[1]), float(w_b[1]), places=6)

        # 3. Serving engine: vectorized EDLAE & Core23 parity, undated neutrality, time-order sensitivity
        engine = Core30ServingEngine(self.pack_v1, catalog=self.cat_v1, verify_sha=True, allow_async_catalog=True)
        h_test = [(i, 2, 9.0) for i in range(12)] + [(25 + i, 2, 9.0) for i in range(12)]
        # Verify ed_res vectorized output matches explicit Python CSR loop
        ew_vec, eb_vec, z_vec = engine.score_edlae_one(h_test)
        idxs_u, w_u = build_user_vector(engine.n_items, h_test)
        ew_ref = np.zeros(engine.n_items, dtype=np.float32)
        ew_ref[engine.ed_active] = z_vec @ engine.ed_lr_V
        for gi, wi in zip(idxs_u, w_u):
            s0, e0 = engine.ed_res.indptr[gi], engine.ed_res.indptr[gi + 1]
            if e0 > s0:
                ew_ref[engine.ed_res.indices[s0:e0]] += wi * engine.ed_res.data[s0:e0]
        self.assertLess(float(np.max(np.abs(ew_vec - ew_ref))), 1e-5)

        # Verify Core23 sparse matvec matches loop accumulation
        prof = engine.core23.build_profile(h_test, timestamps=[now_s - 2 * year] * 12 + [now_s - 86400] * 12, now_ts=now_s)
        sc_vec = engine.core23.score_all(prof, seed=42)
        tag_loop = np.zeros(engine.n_items, dtype=np.float32)
        for t, w in prof.tag_affinity.items():
            ids_t = engine.core23.tag_to_items.get(t)
            if ids_t is not None:
                tag_loop[ids_t] += w
        cr_loop = np.zeros(engine.n_items, dtype=np.float32)
        for c, w in prof.creator_affinity.items():
            ids_c = engine.core23.creator_to_items.get(c)
            if ids_c is not None:
                cr_loop[ids_c] += w
        t_idx = [engine.core23._tag_vocab[t] for t, w in prof.tag_affinity.items() if w != 0.0 and t in engine.core23._tag_vocab]
        t_w = np.asarray([w for t, w in prof.tag_affinity.items() if w != 0.0 and t in engine.core23._tag_vocab], dtype=np.float32)
        tag_matvec = np.asarray(t_w @ engine.core23._tag_mat[t_idx], dtype=np.float32).ravel()
        self.assertLess(float(np.max(np.abs(tag_loop - tag_matvec))), 1e-5)
        self.assertTrue(np.all(np.isfinite(sc_vec)))

        # Time-order sensitivity in recommend_one (normal vs reversed timestamps + ms parity)
        ts_fwd = [now_s - 4 * year] * 12 + [now_s - 86400 * 10] * 12
        ts_rev = [now_s - 86400 * 10] * 12 + [now_s - 4 * year] * 12
        ts_fwd_ms = [t * 1000.0 for t in ts_fwd]
        r_fwd, _ = engine.recommend_one(h_test, top_k=15, algorithm="pareto", timestamps=ts_fwd, now_ts=now_s)
        r_fwd_ms, _ = engine.recommend_one(h_test, top_k=15, algorithm="pareto", timestamps=ts_fwd_ms, now_ts=now_s)
        r_rev, _ = engine.recommend_one(h_test, top_k=15, algorithm="pareto", timestamps=ts_rev, now_ts=now_s)
        self.assertEqual(r_fwd, r_fwd_ms)
        self.assertNotEqual(r_fwd, r_rev)

        # Undated public presets produce exact same output with decay disabled vs enabled
        old_hl = engine.cfg["inference_recency_half_life_years"]
        for preset in SAMPLE_PERSONAS:
            hp = [
                (engine.catalog.id_to_idx[int(c["subjectId"])], int(c.get("status", 2)), float(c.get("rating", 0)))
                for c in preset["collections"] if int(c["subjectId"]) in engine.catalog.id_to_idx
            ]
            if not hp:
                continue
            r_on, _ = engine.recommend_one(hp, top_k=10, algorithm="pareto", timestamps=[0.0] * len(hp), now_ts=now_s)
            engine.cfg["inference_recency_half_life_years"] = 0.0
            r_off, _ = engine.recommend_one(hp, top_k=10, algorithm="pareto", timestamps=[0.0] * len(hp), now_ts=now_s)
            engine.cfg["inference_recency_half_life_years"] = old_hl
            self.assertEqual(r_on, r_off)

        # 4. _build_history_from_collections keeps newest 600 items from unsorted input & normalizes ms timestamps
        unsorted_cols = []
        # 650 items where items 0..79 are valid catalog entries; put newest timestamps at the end (>600)
        for k in range(600):
            unsorted_cols.append({"subjectId": 100 + (k % 60), "status": 2, "rating": 8, "updatedAt": 1700000000 + k})
        newest_cols = [
            {"subjectId": 160 + j, "status": 2, "rating": 9, "updatedAt": int((now_s - 60 + j) * 1000)}
            for j in range(10)
        ]
        # Force >600 unique valid catalog entries by building a small 620-item catalog view
        sids_620 = list(range(100, 720))
        snap_620 = _write_synthetic_snapshot(self.tmp / "snap_620", sids_620, vector_version=7001)
        cat_620 = Catalog.load(snap_620)
        big_cols = [{"subjectId": 100 + k, "status": 2, "rating": 8, "updatedAt": 1700000000 + k} for k in range(610)]
        big_cols.extend({"subjectId": 710 + j, "status": 2, "rating": 9, "updatedAt": int((now_s - 10 + j) * 1000)} for j in range(10))
        # Reverse so oldest are first!
        big_cols_unsorted = list(big_cols[:610]) + list(big_cols[610:])
        h600, ts600, stats600 = _build_history_from_collections(big_cols_unsorted, cat_620)
        self.assertEqual(len(h600), 600)
        self.assertEqual(stats600["matchedAnimeCount"], 600)
        kept_sids = {cat_620.subjects[idx].subject_id for idx, _, _ in h600}
        for j in range(10):
            self.assertIn(710 + j, kept_sids)
        self.assertNotIn(100, kept_sids)
        self.assertLess(max(ts600), 1e11)

        # 4b. Regression: 600 valid mapped items + 60 newer duplicate/unmapped/invalid/NSFW rows -> still keeps all 600 valid items!
        snap_dup = _write_synthetic_snapshot(self.tmp / "snap_dup_600", list(range(100, 702)), vector_version=7002, nsfw_sids={701})
        cat_dup = Catalog.load(snap_dup)
        mixed_660 = []
        # 20 unmapped, 15 duplicate newer entries of subjectId=100..114, 15 invalid, 10 NSFW (total 60 noise rows with newest ts)
        for i in range(20):
            mixed_660.append({"subjectId": 990000 + i, "status": 2, "rating": 9, "updatedAt": int(now_s) + 500 + i})
        for i in range(15):
            mixed_660.append({"subjectId": 100 + i, "status": 2, "rating": 10, "updatedAt": int(now_s) + 400 + i})
        for i in range(15):
            mixed_660.append({"subjectId": 100 + i, "status": 99, "rating": 8, "updatedAt": int(now_s) + 300 + i})
        for i in range(10):
            mixed_660.append({"subjectId": 701, "status": 2, "rating": 8, "updatedAt": int(now_s) + 200 + i})
        # 600 valid mapped entries (subjectIds 100..699) with older timestamps
        for i in range(600):
            mixed_660.append({"subjectId": 100 + i, "status": 2, "rating": 7, "updatedAt": 1700000000 + i})
        h_mixed, ts_mixed, stats_mixed = _build_history_from_collections(mixed_660, cat_dup)
        self.assertEqual(len(h_mixed), 600)
        self.assertEqual(stats_mixed["matchedAnimeCount"], 600)
        self.assertEqual(stats_mixed["unmappedOrNsfwIgnored"], 30)
        by_sid = {cat_dup.subjects[idx].subject_id: (st, rt, ts) for (idx, st, rt), ts in zip(h_mixed, ts_mixed)}
        self.assertEqual(len(by_sid), 600)
        # Duplicate subjectId=100 kept the newer rating=10 and newer timestamp
        self.assertEqual(by_sid[100][1], 10.0)
        self.assertEqual(by_sid[100][2], float(int(now_s) + 400))
        # Valid non-duplicated subjectId=115 kept rating=7
        self.assertEqual(by_sid[115][1], 7.0)

        # 4c. Regression: duplicate tags/creators on a subject must not double-count in Core23Engine sparse matvec
        from fanji_rec.core23 import Core23Engine
        dup_subjs = []
        for idx, (sid, tags, creators) in enumerate([
            (1, ("科幻", "科幻"), ("MAPPA", "MAPPA")),
            (2, ("科幻", "科幻"), ("MAPPA", "MAPPA")),
            (3, ("日常",), ("Kyoto Animation",)),
        ]):
            dup_subjs.append(SubjectMeta(
                subject_id=sid, idx=idx, name=f"S{sid}", name_cn=f"测试{sid}",
                score=8.0, rating_total=1000, rank=10 + idx, nsfw=False,
                date="2024-01-01", platform="TV", episodes="12",
                tags=tags, content_tags=tags, meta_tags=(), creators=creators,
                studio=creators[0], relation_known=True, relation_type="entry",
                series_key=f"series:{sid}", ip_key=f"ip:{sid}", is_mainline=True,
                entry_subject_id=sid, predecessor_ids=(), related_ids=(),
                series_member_ids=(sid,), bayes_quality=0.8,
            ))
        vecs_dup = np.zeros((3, DIMENSION), dtype=np.float32)
        vecs_dup[:, 0] = 1.0
        cat_dup_tags = Catalog({"vectorVersion": 1, "base": {"sha256": "0" * 64}}, {}, dup_subjs, vecs_dup)
        c23_dup = Core23Engine(cat_dup_tags)
        # Verify CSR matrices have no duplicate indices and all nonzeros are 1.0
        self.assertEqual(c23_dup._tag_mat.nnz, int(np.sum(c23_dup._tag_mat.data == 1.0)))
        self.assertEqual(len(c23_dup.tag_to_items["科幻"]), 2)
        self.assertEqual(len(c23_dup.creator_to_items["MAPPA"]), 2)
        prof_dup = c23_dup.build_profile([(0, 2, 10.0)])
        # Build legacy-equivalent tag_sum and creator_sum via fancy indexing (which deduplicates indices)
        t_legacy = np.zeros(cat_dup_tags.n_items, dtype=np.float32)
        for t, w in prof_dup.tag_affinity.items():
            t_legacy[c23_dup.tag_to_items[t]] += w
        c_legacy = np.zeros(cat_dup_tags.n_items, dtype=np.float32)
        for c, w in prof_dup.creator_affinity.items():
            c_legacy[c23_dup.creator_to_items[c]] += w
        t_score_legacy = np.clip(t_legacy / c23_dup.tag_lens, -1.0, 1.0)
        c_score_legacy = np.clip(c_legacy / c23_dup.creator_lens, -1.0, 1.0)
        # With rating=10 -> w=1.0, tag_aff["科幻"]=2.0, wait: check exact matvec vs legacy fancy-index equivalence!
        t_idx_d = [c23_dup._tag_vocab[t] for t, w in prof_dup.tag_affinity.items() if w != 0.0]
        t_w_d = np.asarray([w for _, w in prof_dup.tag_affinity.items() if w != 0.0], dtype=np.float32)
        t_sparse = np.asarray(t_w_d @ c23_dup._tag_mat[t_idx_d], dtype=np.float32).ravel()
        t_score_sparse = np.clip(t_sparse / c23_dup.tag_lens, -1.0, 1.0)
        c_idx_d = [c23_dup._creator_vocab[c] for c, w in prof_dup.creator_affinity.items() if w != 0.0]
        c_w_d = np.asarray([w for _, w in prof_dup.creator_affinity.items() if w != 0.0], dtype=np.float32)
        c_sparse = np.asarray(c_w_d @ c23_dup._creator_mat[c_idx_d], dtype=np.float32).ravel()
        c_score_sparse = np.clip(c_sparse / c23_dup.creator_lens, -1.0, 1.0)
        self.assertLess(float(np.max(np.abs(t_score_sparse - t_score_legacy))), 1e-6)
        self.assertLess(float(np.max(np.abs(c_score_sparse - c_score_legacy))), 1e-6)
        # Also verify explicit tag_affinity=1.0 -> 1.0/2 = 0.5 (not 1.0)
        prof_unit = type(prof_dup)(
            user_vector=prof_dup.user_vector, long_term=prof_dup.long_term, short_term=prof_dup.short_term,
            recent_strength=0.0, cold_start=False, cluster_vectors=prof_dup.cluster_vectors,
            cluster_weights=prof_dup.cluster_weights, tag_affinity={"科幻": 1.0}, creator_affinity={"MAPPA": 1.0},
            source_ids=set(),
        )
        t_u = np.asarray(np.asarray([1.0], dtype=np.float32) @ c23_dup._tag_mat[[c23_dup._tag_vocab["科幻"]]], dtype=np.float32).ravel()
        self.assertAlmostEqual(float((t_u / c23_dup.tag_lens)[1]), 0.5, places=6)
        sc_unit = c23_dup.score_all(prof_unit, seed=42, include_exploration=False)
        sc_unit_expected = (
            c23_dup.W_SEMANTIC * (vecs_dup @ prof_unit.user_vector)
            + c23_dup.W_TAG * np.array([0.5, 0.5, 0.0], dtype=np.float32)
            + c23_dup.W_CREATOR * np.array([0.5, 0.5, 0.0], dtype=np.float32)
            + c23_dup.W_QUALITY * cat_dup_tags.bayes_qualities
        )
        self.assertLess(float(np.max(np.abs(sc_unit - sc_unit_expected))), 1e-6)

        # 5. EngineRuntime.reload skips incomplete (complete: false) intermediate catalog manifests
        ctl.cmd_activate(self.state_dir, "core30-test-v1", self.snap_v1, None)
        rt = EngineRuntime(catalog_dir=self.snap_v1, state_dir=self.state_dir)
        m_path = self.snap_v1 / "manifest"
        m_obj = json.loads(m_path.read_text(encoding="utf-8"))
        m_obj["vectorVersion"] = 9999
        m_obj["complete"] = False
        m_path.write_text(json.dumps(m_obj), encoding="utf-8")
        skipped = rt.reload(force=False)
        self.assertFalse(skipped["reloaded"])
        self.assertTrue(skipped.get("skippedIncomplete"))
        self.assertEqual(rt.engine().catalog.vector_version, 1001)


if __name__ == "__main__":
    unittest.main()
