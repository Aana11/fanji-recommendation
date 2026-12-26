from datetime import datetime, timezone, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from fanji_rec.serving.feedback import CARD_VOTES, FeedbackStore
from fanji_rec.weekly import report


class DiscoveryTest(TestCase):
    def test_weekly_latest_judgment_and_visibility(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "feedback.sqlite3"
            store = FeedbackStore(path)
            tokens = [store.issue("model", "pareto", i, "client",
                                  ["mix", i, "catalog", "outside", 0.01, -0.1, 0, 1, 1])
                      for i in range(1, 7)]
            today = datetime.now(timezone.utc).date()
            self.assertEqual(report(path, today)["cohorts"], [])
            self.assertEqual(store.visible(tokens[:2] * 2 + [tokens[2] + "x"]), 4)
            for i, vote in enumerate(CARD_VOTES, 1):
                claim = store.verify(tokens[i])
                store.record_card_vote(claim, "neutral")
                store.record_card_vote(claim, vote)
            store = FeedbackStore(path)
            self.assertEqual(store.card_status(tokens), {str(i): v for i, v in enumerate(CARD_VOTES, 1)})
            store.visible(tokens[:5])
            data = report(path, today)
            row = next(r for r in data["cohorts"] if r["axis"] == "all")
            self.assertEqual((row["shown"], row["rated"], row["acceptance"]), (5, 4, 0.5))
            self.assertEqual(set(row["counts"].values()), {1})
            self.assertNotIn("assessment_id", str(data))
            self.assertEqual(report(path, today - timedelta(days=7))["cohorts"], [])

    def test_outcomes_are_separate_reversible_and_exported_without_identifiers(self):
        import json
        from fanji_rec.weekly import publish
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "feedback.sqlite3"
            store = FeedbackStore(path)
            tokens = [store.issue("model", "pareto", i, "client",
                                  ["mix", 7, "catalog", "outside", 0.01, -0.1, 0, 1, 1])
                      for i in (12345, 23456, 34567)]
            today = datetime.now(timezone.utc).date()
            store.visible(tokens[:2], [2, 3], True)
            store.visible(tokens[2:])
            self.assertFalse(store.action(tokens[2], "wish"))
            for action in ("detail", "detail", "wish", "wish", "doing", "collect", "dropped", "clear", "clear"):
                self.assertTrue(store.action(tokens[0], action))
            store.action(tokens[1], "doing")
            store.record_card_vote(store.verify(tokens[0]), "interested")
            monday = today - timedelta(days=today.weekday())
            publish(path, Path(tmp), monday + timedelta(days=7))
            publish(path, Path(tmp), monday + timedelta(days=14))
            text = (Path(tmp) / (monday.isoformat() + ".json")).read_text()
            for hidden in (tokens[0], "12345", "assessment_id", "feedbackToken", "subject_id"):
                self.assertNotIn(hidden, text)
            data = json.loads(text)
            self.assertTrue(data["final"])
            row = next(r for r in data["cohorts"] if r["axis"] == "all")
            self.assertEqual((row["positive_rating_rate"], row["detail_click_rate"],
                              row["collection_conversion_rate"]), (1, .5, .5))
            self.assertEqual(row["actions"]["dropped"], 0)
            self.assertEqual(row["counts"]["unrated"], 2)
            self.assertEqual(row["shown"], 3)

    def test_uniform_labelled_slots_and_joint_probabilities(self):
        import random
        from types import SimpleNamespace
        import numpy as np
        from fanji_rec.exploration import mix
        n = 34
        mask = np.ones(n, dtype=bool)
        catalog = SimpleNamespace(n_items=n, is_valid_entry=mask, non_nsfw_mask=mask,
                                  idx_to_series=list(range(n)), fingerprints=list(range(n)),
                                  rating_totals=[0] * n, dates=[""] * n,
                                  collapse_and_filter_scores=lambda *a, **kw: list(enumerate(range(n))),
                                  entered_series_keys=lambda history: set())
        rng = random.Random(17)
        counts = np.zeros((2, 17))
        for _ in range(3400):
            ids, context = mix(catalog, [], mask, list(range(20)), np.zeros(n), np.zeros(n),
                               {}, 0, 1798300800, None, rng)
            self.assertEqual(ids[:3], [0, 1, 2])
            self.assertEqual(len(set(ids)), 20)
            for k, (kind, size) in enumerate((("edge", 6), ("outside", 10))):
                row, = [r for r in context.values() if r[3] == kind]
                counts[k, row[1] - 4] += 1
                self.assertAlmostEqual(row[4], 1 / (17 * size))
        self.assertTrue(np.all(abs(counts - 200) < 55))
