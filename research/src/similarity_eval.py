"""Evaluation of Item Collaborative Similarity vs Semantic Similarity, and User-User Similarity.

Directly addresses:
- "用户相似度与作品协同相似度"
- "跨题材作品发现能力"
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Set, Tuple

import numpy as np

from .catalog import Catalog
from .evaluator import EvalUser


def evaluate_item_similarity(
    catalog: Catalog,
    users: Sequence[EvalUser],
    get_neighbors_fn: Callable[[int, int], List[Tuple[int, float]]],
    top_k: int = 20,
    max_queries: int = 1000,
) -> dict:
    """Evaluate item-to-item similarity quality:

    Given a user's single highest-rated seed anime (from history), check whether the seed item's
    top-K similar items (collapsed to distinct non-entered series) hit the user's held-out targets,
    AND measure how often those neighbors are cross-genre vs same-genre and their semantic cosine!
    """
    vecs = catalog.vectors
    hits10 = hits20 = 0
    ndcg20_sum = 0.0
    sem_sim_sum = 0.0
    tag_jacc_sum = 0.0
    cross_genre_neighbor_cnt = 0
    total_neighbor_cnt = 0
    cross_genre_hits = 0
    total_hits = 0
    evaluated = 0

    discounts = 1.0 / np.log2(np.arange(2, top_k + 2, dtype=np.float64))

    for u in users:
        if evaluated >= max_queries:
            break
        # Pick highest-rated COLLECT seed item
        pos_hist = [(idx, r) for idx, st, r in u.history if st == 2 and (r == 0 or r >= 8)]
        if not pos_hist or not u.target_series:
            continue
        pos_hist.sort(key=lambda x: (-x[1], x[0]))
        seed_idx = pos_hist[0][0]
        seed_sk = catalog.idx_to_series[seed_idx]
        seed_tags = catalog.content_tag_sets[seed_idx]

        raw_nbs = get_neighbors_fn(seed_idx, top_k * 5)
        if not raw_nbs:
            continue

        # Collapse to distinct valid entry series excluding seed's own series
        filtered: List[int] = []
        used_sk = {seed_sk}
        for nb_idx, _ in raw_nbs:
            if nb_idx < 0 or nb_idx >= catalog.n_items:
                continue
            if catalog.subjects[nb_idx].nsfw:
                continue
            e_idx = int(catalog.entry_idx_for_item[nb_idx])
            if e_idx < 0:
                continue
            sk = catalog.idx_to_series[e_idx]
            if sk in used_sk:
                continue
            used_sk.add(sk)
            filtered.append(e_idx)
            if len(filtered) >= top_k:
                break

        if not filtered:
            continue

        evaluated += 1
        h_flags = [1 if catalog.idx_to_series[i] in u.target_series else 0 for i in filtered]
        if any(h_flags[:10]):
            hits10 += 1
        if any(h_flags[:20]):
            hits20 += 1
        dcg = sum(h * discounts[p] for p, h in enumerate(h_flags[:20]))
        idcg = float(discounts[: min(20, len(u.target_series))].sum())
        ndcg20_sum += dcg / idcg if idcg > 0 else 0.0

        s_vec = vecs[seed_idx]
        for p, nb_idx in enumerate(filtered):
            sem_sim_sum += float(np.dot(s_vec, vecs[nb_idx]))
            nb_tags = catalog.content_tag_sets[nb_idx]
            uni = len(seed_tags | nb_tags)
            jacc = len(seed_tags & nb_tags) / uni if uni > 0 else 0.0
            tag_jacc_sum += jacc
            is_cg = jacc < 0.15
            total_neighbor_cnt += 1
            if is_cg:
                cross_genre_neighbor_cnt += 1
            if h_flags[p]:
                total_hits += 1
                if is_cg:
                    cross_genre_hits += 1

    n = max(1, evaluated)
    return {
        "queries": evaluated,
        "seed_hit10": round(hits10 / n, 6),
        "seed_hit20": round(hits20 / n, 6),
        "seed_ndcg20": round(ndcg20_sum / n, 6),
        "mean_neighbor_semantic_sim": round(sem_sim_sum / max(1, total_neighbor_cnt), 4),
        "mean_neighbor_tag_jaccard": round(tag_jacc_sum / max(1, total_neighbor_cnt), 4),
        "cross_genre_neighbor_rate": round(cross_genre_neighbor_cnt / max(1, total_neighbor_cnt), 4),
        "cross_genre_hit_share": round(cross_genre_hits / max(1, total_hits), 4),
        "total_hits": total_hits,
    }


def evaluate_user_similarity(
    catalog: Catalog,
    users: Sequence[EvalUser],
    user_vectors: np.ndarray,  # (len(users), d) float32 representing each benchmark user
    top_k_neighbors: int = 10,
) -> dict:
    """Evaluate how well nearest-neighbor users in a representation space share true future/held-out tastes!

    For each benchmark user u, find their top-K most similar peers among the other benchmark users
    using cosine similarity in the given user embedding space, then measure:
    - Target Series Overlap@10: do u's peers also like u's HELD-OUT target series?
    - History Jaccard@10: surface history overlap (vs hidden target agreement!)
    - Rating Agreement (MAE / Pearson correlation on shared rated anime)
    """
    n = len(users)
    if n < top_k_neighbors + 2:
        return {"users": 0}

    norms = np.linalg.norm(user_vectors, axis=1, keepdims=True)
    valid = (norms.ravel() > 1e-8)
    U = np.zeros_like(user_vectors, dtype=np.float32)
    U[valid] = user_vectors[valid] / norms[valid]

    sim_mat = U @ U.T
    np.fill_diagonal(sim_mat, -2.0)

    # Precompute series sets & rating dicts for all benchmark users
    hist_series: List[Set[str]] = []
    all_pos_series: List[Set[str]] = []
    rating_maps: List[Dict[int, float]] = []
    for u in users:
        hs = {catalog.idx_to_series[i] for i, st, r in u.history if st in (2, 3) and (r == 0 or r >= 7)}
        hist_series.append(hs)
        all_pos_series.append(hs | u.target_series)
        rm = {i: r for i, st, r in u.history if st in (2, 3) and r >= 1}
        rating_maps.append(rm)

    target_hit_rate = 0.0
    target_jaccard_sum = 0.0
    hist_jaccard_sum = 0.0
    rating_mae_sum = 0.0
    rating_pairs = 0
    evaluated = 0

    for i, u in enumerate(users):
        if not valid[i] or not u.target_series:
            continue
        evaluated += 1
        row = sim_mat[i]
        nbs = np.argpartition(row, -top_k_neighbors)[-top_k_neighbors:]
        nbs = nbs[np.argsort(-row[nbs])]

        # Check how many of u's held-out targets appear in peers' positive series!
        peer_union: Set[str] = set()
        hj_acc = 0.0
        tj_acc = 0.0
        for nb in nbs:
            nb = int(nb)
            peer_union |= all_pos_series[nb]
            u_h = hist_series[i]
            n_h = hist_series[nb]
            if u_h or n_h:
                hj_acc += len(u_h & n_h) / max(1, len(u_h | n_h))
            # Fraction of u's held-out targets liked by this peer
            tj_acc += len(u.target_series & all_pos_series[nb]) / len(u.target_series)

            # Shared rated anime MAE
            rm_u = rating_maps[i]
            rm_n = rating_maps[nb]
            if len(rm_u) <= len(rm_n):
                shared = [abs(r - rm_n[k]) for k, r in rm_u.items() if k in rm_n]
            else:
                shared = [abs(rm_u[k] - r) for k, r in rm_n.items() if k in rm_u]
            if shared:
                rating_mae_sum += sum(shared)
                rating_pairs += len(shared)

        target_hit_rate += len(u.target_series & peer_union) / len(u.target_series)
        target_jaccard_sum += tj_acc / top_k_neighbors
        hist_jaccard_sum += hj_acc / top_k_neighbors

    d = max(1, evaluated)
    return {
        "users": evaluated,
        "top10_peers_target_recall": round(target_hit_rate / d, 6),
        "mean_peer_target_agreement": round(target_jaccard_sum / d, 6),
        "mean_peer_history_jaccard": round(hist_jaccard_sum / d, 6),
        "shared_anime_rating_mae": round(rating_mae_sum / max(1, rating_pairs), 4),
        "shared_rating_pairs": rating_pairs,
    }
