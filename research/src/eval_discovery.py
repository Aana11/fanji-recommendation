"""Paired temporal benchmark plus ten successive batches on the frozen serving pack."""
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np

from eval_recency_202612 import Catalog, Core23ProdBudgetEngine, Core30ServingEngine, TEST_END_2023


def measure(engine, users, pages, mask, new=None):
    rng = random.Random(20261226)
    rows = []
    for user in users:
        kwargs = dict(exists_mask=mask, is_new_item=new, timestamps=user.history_timestamps,
                      now_ts=user.eval_now_ts, include_explanations=True)
        seen = set()
        for page in range(pages):
            baseline, base = engine.recommend_one(user.history, **kwargs)
            ids, info = engine.recommend_one(user.history, discovery_batch=page, discovery_rng=rng, **kwargs)
            assert not set(ids).intersection(i for i, _, _ in user.history)
            assert all(mask[i] and not engine.catalog.subjects[i].nsfw for i in ids)
            if page == 0:
                assert baseline[:3] == ids[:3]
            for strategy, items, cost in [('fixed', baseline, base), ('mix', ids, info)]:
                vectors = engine.catalog.vectors[items]
                ij = np.triu_indices(len(items), 1)
                series = {engine.catalog.idx_to_series[i] for i in items}
                rows.append(dict(strategy=strategy, batch=page,
                                 recall=len(series & user.target_series) / max(1, len(user.target_series)),
                                 overlap=len(set(items) & set(baseline)) / 20,
                                 repeat=(len(set(ids) & seen) / len(ids) if strategy == 'mix' else float(page > 0)),
                                 diversity=float(1 - (vectors @ vectors.T)[ij].mean()),
                                 ms=cost['latency_ms']))
            seen.update(ids)
    for strategy in ['fixed', 'mix']:
        group = [r for r in rows if r['strategy'] == strategy]
        first = [r for r in group if not r['batch']]
        print(json.dumps(dict(strategy=strategy, users=len(users), pages=pages,
                              recall20=float(np.mean([r['recall'] for r in first])) if pages == 1 else None,
                              overlap=float(np.mean([r['overlap'] for r in first])),
                              diversity=float(np.mean([r['diversity'] for r in group])),
                              repeat=float(np.mean([r['repeat'] for r in group])),
                              ms=np.percentile([r['ms'] for r in (group)],
                                               [50, 95]).tolist())))


def independent(engine, users, mask, new):
    """Exclude every profile used for initial slot tuning. No model files are written."""
    from fanji_rec.pack import FROZEN_SERVING_DEFAULTS
    used = {u.user_idx for u in random.Random(42).sample(users, 128)}
    remaining = [u for u in users if u.user_idx not in used and u.target_series]
    sample = random.Random(122702).sample(remaining, 256)
    original = engine.cfg
    weights = original.get("adaptive_content_weights", FROZEN_SERVING_DEFAULTS["adaptive_content_weights"])
    for arm in ("baseline", "mix", "budget800", "content+5pp"):
        engine.cfg = dict(original)
        if arm == "content+5pp":
            engine.cfg["adaptive_content_weights"] = {k: min(1, v + .05) for k, v in weights.items()}
        recalls, ndcg, candidates, costs, tail = [], [], [], [], []
        unique = set()
        for j, u in enumerate(sample):
            ids, info = engine.recommend_one(
                u.history, exists_mask=mask, is_new_item=new, timestamps=u.history_timestamps,
                now_ts=u.eval_now_ts, include_explanations=True, budget=800 if arm == "budget800" else None,
                discovery_batch=None if arm == "baseline" else 0, discovery_rng=random.Random(12800 + j))
            assert len(ids) == len(set(ids)) == 20 and all(mask[i] for i in ids)
            series = [engine.catalog.idx_to_series[i] for i in ids]
            hits = set(series) & u.target_series
            recalls.append(len(hits) / len(u.target_series))
            if u.tail_target_series:
                tail.append(len(hits & u.tail_target_series) / len(u.tail_target_series))
            gains = 1 / np.log2(np.arange(2, 22))
            ndcg.append(sum(g for g, k in zip(gains, series) if k in hits) /
                        gains[:len(u.target_series)].sum())
            candidates.append(info["stage1_count"])
            costs.append(info["latency_ms"])
            unique.update(ids)
        print(json.dumps(dict(arm=arm, profiles=len(sample), recall=np.mean(recalls), ndcg=np.mean(ndcg),
                              tail_recall=np.mean(tail) if tail else None, tail_profiles=len(tail),
                              unique=len(unique), mean_candidates=np.mean(candidates),
                              p95_ms=np.percentile(costs, 95))), flush=True)
    engine.cfg = original


def main(root):
    catalog = Catalog.load(root / 'raw/snapshot')
    p2 = root / 'dataset_p2_temporal'
    meta = np.load(p2 / 'tcut_metadata.npz')
    mask = np.array([not s.nsfw and (not s.date or s.date <= TEST_END_2023) for s in catalog.subjects])
    with (p2 / 'eval_test.pkl').open('rb') as f:
        all_users = pickle.load(f)['users']
        users = random.Random(42).sample(all_users, 128)
    core = Core23ProdBudgetEngine(catalog, meta['tcut_bayes_quality'], meta['tcut_votes'])
    engine = Core30ServingEngine(root / 'frozen_packs/core30_tcut2022_fp16', catalog, core23_engine=core)
    if "--independent" in sys.argv:
        return independent(engine, all_users, mask, mask & meta["is_new_item"].astype(bool))
    measure(engine, users, 1, mask, mask & meta['is_new_item'].astype(bool))
    del engine
    engine = Core30ServingEngine(Path(sys.argv[2]), catalog, allow_async_catalog=True)
    # Historical profiles on a newer model are only a load fixture, never a relevance holdout.
    measure(engine, users[:12], 10, catalog.non_nsfw_mask)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
