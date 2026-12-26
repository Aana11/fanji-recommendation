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
