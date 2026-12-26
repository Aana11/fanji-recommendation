"""Read-only weekly exposure cohorts. Run locally alongside the restricted SQLite DB."""
import argparse
import json
import sqlite3
import os
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .serving.feedback import CARD_VOTES

EPOCH = date(1970, 1, 1)


def report(path, start):
    day = (start - EPOCH).days
    groups = defaultdict(Counter)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for model, policy, recall, kind, pos, tail, recent, fusion, content, vote, display, eligible, detail, state in db.execute("""
            SELECT model, policy, recall, kind, position, long_tail, recent, fusion, content, vote,
                   display_position, eligible, detail, state
            FROM discovery_visible_v1 LEFT JOIN card_feedback_v2 USING (assessment_id)
            LEFT JOIN discovery_outcomes USING (assessment_id)
            WHERE shown_day >= ? AND shown_day < ?
        """, (day, day + 7)):
            for axis, value in (("all", "all"), ("position", pos), ("display", display or 0), ("long_tail", tail),
                                ("recent", recent), ("content_positive", int(content > 0)),
                                ("fusion_positive", int(fusion > 0)), ("recall", recall)):
                bucket = groups[model, policy, kind, axis, value]
                bucket[vote or "unrated"] += 1
                if eligible:
                    bucket["eligible"] += 1
                    bucket["detail"] += detail
                    if state:
                        bucket[state] += 1
    rows = []
    for (model, policy, kind, axis, value), counts in sorted(groups.items()):
        shown = sum(counts[k] for k in (*CARD_VOTES, "unrated"))
        eligible = counts["eligible"]
        converted = sum(counts[k] for k in ("wish", "doing", "collect"))
        rated = shown - counts["unrated"]
        positive = counts["very_accurate"] + counts["interested"]
        total = sum(groups[model, policy, kind, "all", "all"][k] for k in (*CARD_VOTES, "unrated"))
        rows.append(dict(model=model, policy=policy, kind=kind, axis=axis, value=value,
                         shown=shown, share=shown / total, rated=rated, response=rated / shown,
                         positive_per_exposure=positive / shown,
                         acceptance=positive / rated if rated else None,
                         positive_rating_rate=positive / rated if rated else None,
                         implicit_eligible=eligible, conversions=converted,
                         detail_click_rate=counts["detail"] / eligible if eligible else None,
                         collection_conversion_rate=converted / eligible if eligible else None,
                         actions={k: counts[k] for k in ("detail", "wish", "doing", "collect", "dropped")},
                         counts={key: counts[key] for key in (*CARD_VOTES, "unrated")}))
    return dict(schema=2, start=start.isoformat(), end_exclusive=(start + timedelta(days=7)).isoformat(),
                cohorts=rows)


def publish(path, directory, today):
    directory.mkdir(mode=0o750, parents=True, exist_ok=True)
    monday = today - timedelta(days=today.weekday())
    for weeks in (2, 1):
        start = monday - timedelta(weeks=weeks)
        data = report(path, start)
        data["final"] = weeks == 2
        data["as_of"] = today.isoformat()
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as f:
            json.dump(data, f, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, directory / (start.isoformat() + ".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("db", type=Path)
    parser.add_argument("start", nargs="?", type=date.fromisoformat)
    parser.add_argument("--publish", type=Path)
    args = parser.parse_args()
    if args.publish and not args.start:
        publish(args.db, args.publish, datetime.now(timezone.utc).date())
    elif args.start and not args.publish:
        print(json.dumps(report(args.db, args.start), ensure_ascii=False, indent=2))
    else:
        parser.error("Select either START or --publish DIRECTORY")
