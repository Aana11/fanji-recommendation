"""Unified evaluation metrics for Recommendation Core 3.0 benchmark.

Measures:
- Accuracy: Hit@10/20, Recall@10/20, NDCG@10/20, MRR@20, MAP@20 (strictly whole-series level)
- Diversity & Coverage: ILD_semantic@20, ILD_tag@20, CatalogCoverage@20, Gini@20, Novelty@20, MeanLogPop@20
- Cross-Genre Discovery: CrossGenreHit@20, CrossGenreRecall@20, CrossGenreShareOfHits@20
- Long-Tail Target Performance: LongTailHit@20, LongTailRecall@20
- Hard Invariants: duplicate_series == 0, invalid_sequel == 0, nsfw == 0, entered_leak == 0
- User Similarity & Item Collaborative Similarity benchmarks
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .catalog import Catalog


@dataclass
class EvalUser:
    user_idx: int
    raw_user_id: int
    cohort: str  # cold_5_14, medium_15_49, active_50_199, heavy_200+
    is_unseen: bool  # True if user was completely held out from CF training
    history: List[Tuple[int, int, float]]  # [(item_idx, status, rating), ...]
    target_series: Set[str]  # held-out positive series keys
    target_entries: Set[int]  # held-out entry item indices
    tail_target_series: Set[str]  # subset of target_series that are long-tail
    dominant_tags: Set[str]  # top-5 content tags in user's positive history
    history_timestamps: Optional[List[float]] = None
    eval_now_ts: Optional[float] = None


def gini_coefficient(counts: np.ndarray) -> float:
    arr = np.sort(counts.astype(np.float64))
    n = len(arr)
    s = arr.sum()
    if n == 0 or s <= 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr) / (n * s)) - (n + 1.0) / n)


def user_dominant_tags(catalog: Catalog, history: List[Tuple[int, int, float]], top_n: int = 5) -> Set[str]:
    """Top-N content tags from user's positive anime history (status in COLLECT/DOING, rating==0 or >=7)."""
    tag_weights: Counter = Counter()
    for idx, status, rating in history:
        if status not in (2, 3):
            continue
        if rating > 0 and rating < 7:
            continue
        w = 1.0 if rating <= 0 else (rating - 5.0) / 5.0
        for t in catalog.subjects[idx].content_tags[:8]:
            tag_weights[t] += w
    return {t for t, _ in tag_weights.most_common(top_n)}


def is_cross_genre_item(catalog: Catalog, item_idx: int, dominant_tags: Set[str]) -> bool:
    """An item is cross-genre for a user if its content tags have <10% Jaccard overlap with user's top-5 genre tags."""
    if not dominant_tags:
        return False
    itags = catalog.content_tag_sets[item_idx]
    if not itags:
        return False
    inter = len(itags & dominant_tags)
    union = len(itags | dominant_tags)
    return (inter / union) < 0.10 if union > 0 else False


def evaluate_predictions(
    catalog: Catalog,
    users: Sequence[EvalUser],
    recommendations: Dict[int, List[int]],  # user_idx -> list of up to 20 recommended entry item_idx
    item_train_counts: np.ndarray,
    total_train_interactions: int,
    k_main: int = 20,
) -> dict:
    """Compute complete suite of accuracy, diversity, cross-genre, long-tail, and invariant metrics."""
    vecs = catalog.vectors
    eligible_total = len(catalog.valid_entry_indices)
    # Self-information novelty: -log2((count + 1) / (total + N))
    denom = float(total_train_interactions + catalog.n_items)
    item_self_info = -np.log2((item_train_counts.astype(np.float64) + 1.0) / denom)

    # Precompute ideal DCG denominators for k=10 and k=20
    discounts = 1.0 / np.log2(np.arange(2, k_main + 2, dtype=np.float64))

    def _agg_bucket(bucket_users: Sequence[EvalUser]) -> dict:
        n = len(bucket_users)
        if n == 0:
            return {"users": 0}

        hit10 = hit20 = 0.0
        rec10 = rec20 = 0.0
        ndcg10 = ndcg20 = 0.0
        mrr20 = map20 = 0.0

        ild_sem_sum = 0.0
        ild_tag_sum = 0.0
        nov_sum = 0.0
        logpop_sum = 0.0

        cg_hit20 = 0.0
        cg_rec20 = 0.0
        total_hits20 = 0
        total_cg_hits20 = 0
        total_cg_recs = 0
        total_recs = 0

        tail_users = 0
        tail_hit20 = 0.0
        tail_rec20 = 0.0

        dup_series = 0
        invalid_seq = 0
        nsfw_cnt = 0
        entered_leak = 0
        rec_item_counts = Counter()

        for u in bucket_users:
            recs = recommendations.get(u.user_idx, [])[:k_main]
            if not recs:
                continue

            # Hard invariant verification
            entered = catalog.entered_series_keys(u.history)
            seen_sk = set()
            for r_idx in recs:
                s = catalog.subjects[r_idx]
                sk = catalog.idx_to_series[r_idx]
                if sk in seen_sk:
                    dup_series += 1
                seen_sk.add(sk)
                if s.nsfw:
                    nsfw_cnt += 1
                if not catalog.is_valid_entry[r_idx]:
                    invalid_seq += 1
                if sk in entered:
                    entered_leak += 1
                rec_item_counts[r_idx] += 1

            # Hits at series level
            target_sks = u.target_series
            n_targets = len(target_sks)
            if n_targets == 0:
                continue

            hits = [1 if catalog.idx_to_series[r_idx] in target_sks else 0 for r_idx in recs]
            h10 = sum(hits[:10])
            h20 = sum(hits[:20])
            hit10 += 1.0 if h10 > 0 else 0.0
            hit20 += 1.0 if h20 > 0 else 0.0
            rec10 += h10 / n_targets
            rec20 += h20 / n_targets

            # NDCG@10 / NDCG@20
            dcg10 = sum(h * discounts[i] for i, h in enumerate(hits[:10]))
            idcg10 = float(discounts[: min(10, n_targets)].sum())
            ndcg10 += dcg10 / idcg10 if idcg10 > 0 else 0.0

            dcg20 = sum(h * discounts[i] for i, h in enumerate(hits[:20]))
            idcg20 = float(discounts[: min(20, n_targets)].sum())
            ndcg20 += dcg20 / idcg20 if idcg20 > 0 else 0.0

            # MRR@20 & MAP@20
            first_hit = next((i + 1 for i, h in enumerate(hits[:20]) if h), 0)
            if first_hit > 0:
                mrr20 += 1.0 / first_hit
            ap = 0.0
            running = 0
            for i, h in enumerate(hits[:20]):
                if h:
                    running += 1
                    ap += running / (i + 1)
            map20 += ap / min(20, n_targets)

            # Diversity (ILD semantic + ILD tag)
            m = len(recs)
            if m >= 2:
                V = vecs[recs]
                sim_mat = V @ V.T
                # Mean off-diagonal cosine distance
                off_sum = float(sim_mat.sum() - np.trace(sim_mat))
                mean_sim = off_sum / (m * (m - 1))
                ild_sem_sum += max(0.0, 1.0 - mean_sim)

                # Tag Jaccard distance
                t_dist = 0.0
                pairs = 0
                tsets = [catalog.content_tag_sets[r] for r in recs]
                for a in range(m):
                    ta = tsets[a]
                    for b in range(a + 1, m):
                        tb = tsets[b]
                        uni = len(ta | tb)
                        t_dist += (1.0 - len(ta & tb) / uni) if uni > 0 else 1.0
                        pairs += 1
                ild_tag_sum += t_dist / max(1, pairs)

            nov_sum += float(item_self_info[recs].mean())
            logpop_sum += float(np.log10(catalog.rating_totals[recs].astype(np.float64) + 1.0).mean())

            # Cross-genre discovery
            cg_flags = [is_cross_genre_item(catalog, r_idx, u.dominant_tags) for r_idx in recs]
            cg_hits = sum(1 for h, cg in zip(hits, cg_flags) if h and cg)
            total_hits20 += h20
            total_cg_hits20 += cg_hits
            total_cg_recs += sum(1 for cg in cg_flags if cg)
            total_recs += m
            if cg_hits > 0:
                cg_hit20 += 1.0
            # Cross-genre targets count
            cg_targets = sum(1 for e_idx in u.target_entries if is_cross_genre_item(catalog, e_idx, u.dominant_tags))
            if cg_targets > 0:
                cg_rec20 += cg_hits / cg_targets

            # Long-tail targets
            if u.tail_target_series:
                tail_users += 1
                th = sum(1 for r_idx in recs if catalog.idx_to_series[r_idx] in u.tail_target_series)
                if th > 0:
                    tail_hit20 += 1.0
                tail_rec20 += th / len(u.tail_target_series)

        # Catalog coverage & Gini across eligible catalog
        cov_series = len({catalog.idx_to_series[i] for i in rec_item_counts})
        counts_vec = np.zeros(eligible_total, dtype=np.float64)
        for pos, cnt in enumerate(rec_item_counts.values()):
            if pos < eligible_total:
                counts_vec[pos] = cnt

        return {
            "users": n,
            "hit10": round(hit10 / n, 6),
            "hit20": round(hit20 / n, 6),
            "recall10": round(rec10 / n, 6),
            "recall20": round(rec20 / n, 6),
            "ndcg10": round(ndcg10 / n, 6),
            "ndcg20": round(ndcg20 / n, 6),
            "mrr20": round(mrr20 / n, 6),
            "map20": round(map20 / n, 6),
            "ild_semantic20": round(ild_sem_sum / n, 6),
            "ild_tag20": round(ild_tag_sum / n, 6),
            "catalog_coverage20": round(cov_series / max(1, eligible_total), 6),
            "unique_recommended_series": cov_series,
            "gini20": round(gini_coefficient(counts_vec), 6),
            "novelty20": round(nov_sum / n, 4),
            "mean_log10_pop20": round(logpop_sum / n, 4),
            "cross_genre_hit20": round(cg_hit20 / n, 6),
            "cross_genre_share_of_hits": round(total_cg_hits20 / max(1, total_hits20), 6),
            "cross_genre_share_of_recs": round(total_cg_recs / max(1, total_recs), 6),
            "long_tail_users": tail_users,
            "long_tail_hit20": round(tail_hit20 / max(1, tail_users), 6),
            "long_tail_recall20": round(tail_rec20 / max(1, tail_users), 6),
            "invariants": {
                "duplicate_series": dup_series,
                "invalid_sequel": invalid_seq,
                "nsfw": nsfw_cnt,
                "entered_series_leak": entered_leak,
            },
        }

    overall = _agg_bucket(users)
    by_split = {
        "in_train": _agg_bucket([u for u in users if not u.is_unseen]),
        "unseen_foldin": _agg_bucket([u for u in users if u.is_unseen]),
    }
    by_cohort = {}
    for cohort in ("cold_5_14", "medium_15_49", "active_50_199", "heavy_200+"):
        by_cohort[cohort] = _agg_bucket([u for u in users if u.cohort == cohort])

    return {
        "overall": overall,
        "by_split": by_split,
        "by_cohort": by_cohort,
    }
