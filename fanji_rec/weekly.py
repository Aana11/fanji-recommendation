"""Read-only weekly exposure cohorts. Run locally alongside the restricted SQLite DB."""
import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from .serving.feedback import CARD_VOTES

EPOCH = date(1970, 1, 1)


def report(path, start):
    day = (start - EPOCH).days
    groups = defaultdict(Counter)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for model, policy, recall, kind, pos, tail, recent, fusion, content, vote in db.execute("""
            SELECT model, policy, recall, kind, position, long_tail, recent, fusion, content, vote
            FROM discovery_visible_v1 LEFT JOIN card_feedback_v2 USING (assessment_id)
            WHERE shown_day >= ? AND shown_day < ?
        """, (day, day + 7)):
            for axis, value in (("all", "all"), ("position", pos), ("long_tail", tail),
                                ("recent", recent), ("content_positive", int(content > 0)),
                                ("fusion_positive", int(fusion > 0)), ("recall", recall)):
                groups[model, policy, kind, axis, value][vote or "unrated"] += 1
    rows = []
    for (model, policy, kind, axis, value), counts in sorted(groups.items()):
        shown = sum(counts.values())
        rated = shown - counts["unrated"]
        positive = counts["very_accurate"] + counts["interested"]
        total = sum(groups[model, policy, kind, "all", "all"].values())
        rows.append(dict(model=model, policy=policy, kind=kind, axis=axis, value=value,
                         shown=shown, share=shown / total, rated=rated, response=rated / shown,
                         positive_per_exposure=positive / shown,
                         acceptance=positive / rated if rated else None,
                         counts={key: counts[key] for key in (*CARD_VOTES, "unrated")}))
    return dict(schema=1, start=start.isoformat(), end_exclusive=(start + timedelta(days=7)).isoformat(),
                cohorts=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("db", type=Path)
    parser.add_argument("start", type=date.fromisoformat)
    args = parser.parse_args()
    print(json.dumps(report(args.db, args.start), ensure_ascii=False, indent=2))
