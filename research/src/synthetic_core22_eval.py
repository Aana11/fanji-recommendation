"""Exact Python mirror of scripts/evaluate-recommendation-quality.mjs (Core 2.2/2.3 99-trial synthetic benchmark).

Allows apples-to-apples comparison of Core 2.3 vs CF/Hybrid models on Fanji's historical
6-cohort (single, multi, minority, recent, sparse, large) whole-series holdout suite.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Set, Tuple

import numpy as np

from .catalog import Catalog

TAGS = ["科幻", "日常", "奇幻", "恋爱", "搞笑", "战斗"]
COHORTS = ["single", "multi", "minority", "recent", "sparse", "large"]


def _hash_order(subject_id: int, seed: int) -> int:
    return ((int(subject_id) ^ int(seed)) * 2654435761) & 0xFFFFFFFF


def build_core22_synthetic_trials(catalog: Catalog, seeds: int = 3, targets: int = 6) -> List[dict]:
    """Generate the exact 99 whole-series leave-out trials defined in scripts/evaluate-recommendation-quality.mjs."""
    # Exact eligibility rule from evaluate-recommendation-quality.mjs lines 78-81:
    eligible = [
        s for s in catalog.subjects
        if (not s.nsfw)
        and s.score >= 6.5
        and s.rating_total >= 500
        and s.relation_known
        and bool(s.series_key)
        and s.is_mainline
        and s.relation_type != "ambiguous"
        and s.subject_id == s.entry_subject_id
        and len(s.predecessor_ids) == 0
    ]

    def unique(rows, seed_val: int):
        seen: Set[str] = set()
        ordered = sorted(rows, key=lambda s: (_hash_order(s.subject_id, seed_val), s.subject_id))
        out = []
        for s in ordered:
            sk = s.canonical_series_key
            if sk in seen:
                continue
            seen.add(sk)
            out.append(s)
        return out

    now_ts = 1792252800.0  # 2026-10-17T16:00:00Z
    trials: List[dict] = []

    for cohort in COHORTS:
        for seed in range(1, seeds + 1):
            taste = TAGS[(seed - 1) % len(TAGS)]
            second = TAGS[(seed + 1) % len(TAGS)]
            one = unique([s for s in eligible if taste in s.tags], seed * 101)
            two = unique([s for s in eligible if second in s.tags], seed * 103)
            seen: Set[str] = set()
            chosen: List[Tuple[int, bool]] = []  # (idx, is_recent)

            def take(pool, count: int, recent: bool = False):
                nonlocal count_left
                count_left = count
                for s in pool:
                    if count_left <= 0:
                        break
                    sk = s.canonical_series_key
                    if sk in seen:
                        continue
                    seen.add(sk)
                    chosen.append((s.idx, recent))
                    count_left -= 1

            count_left = 0
            if cohort == "single":
                take(one, 18)
            elif cohort == "multi":
                take(one, 12)
                take(two, 12)
            elif cohort == "minority":
                take(one, 24)
                take(two, 8)
            elif cohort == "recent":
                take(one, 18)
                take(two, 8, recent=True)
            elif cohort == "sparse":
                take(one, 3)
            elif cohort == "large":
                take(unique(eligible, seed * 107), 180)

            if cohort in ("minority", "recent"):
                target_rows = [c for c in chosen if second in catalog.subjects[c[0]].tags][-targets:]
            else:
                target_rows = chosen[-targets:]

            for fold, (t_idx, _) in enumerate(target_rows):
                target_sk = catalog.idx_to_series[t_idx]
                history: List[Tuple[int, int, float]] = []
                timestamps: List[float] = []
                for idx, is_recent in chosen:
                    if catalog.idx_to_series[idx] == target_sk:
                        continue
                    history.append((idx, 2, 9.0))  # COLLECT, rating=9
                    timestamps.append(now_ts - (3 if is_recent else 120) * 86400.0)
                trials.append({
                    "cohort": cohort,
                    "seed": seed,
                    "fold": fold,
                    "target_idx": t_idx,
                    "target_series": target_sk,
                    "history": history,
                    "timestamps": timestamps,
                    "now_ts": now_ts,
                    "eval_seed": seed * 991 + fold,
                })

    return trials


def run_core22_synthetic_suite(
    catalog: Catalog,
    trials: List[dict],
    recommend_fn: Callable[[dict], List[int]],
) -> dict:
    """Run any recommender on the 99-trial Core 2.2 synthetic whole-series holdout suite."""
    by_cohort: Dict[str, List[Tuple[int, int, float, float]]] = {c: [] for c in COHORTS}
    all_rows: List[Tuple[int, int, float, float]] = []

    for tr in trials:
        recs = recommend_fn(tr)[:20]
        target_sk = tr["target_series"]
        pos = 0
        for rank, idx in enumerate(recs, start=1):
            if catalog.idx_to_series[idx] == target_sk:
                pos = rank
                break
        h10 = 1 if (0 < pos <= 10) else 0
        h20 = 1 if (0 < pos <= 20) else 0
        mrr = 1.0 / pos if pos > 0 else 0.0
        ndcg = 1.0 / math.log2(pos + 1) if pos > 0 else 0.0
        row = (h10, h20, mrr, ndcg)
        all_rows.append(row)
        by_cohort[tr["cohort"]].append(row)

    def summarize(rows):
        n = max(1, len(rows))
        return {
            "trials": len(rows),
            "hit10": round(sum(r[0] for r in rows) / n, 6),
            "hit10_count": sum(r[0] for r in rows),
            "hit20": round(sum(r[1] for r in rows) / n, 6),
            "hit20_count": sum(r[1] for r in rows),
            "mrr20": round(sum(r[2] for r in rows) / n, 6),
            "ndcg20": round(sum(r[3] for r in rows) / n, 6),
        }

    return {
        "overall": summarize(all_rows),
        "by_cohort": {c: summarize(by_cohort[c]) for c in COHORTS},
    }
