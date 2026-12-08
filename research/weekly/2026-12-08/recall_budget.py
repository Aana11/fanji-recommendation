"""Offline fixed-model serving sensitivity check; uses no user data."""
import argparse
import json
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from fanji_rec.catalog import Catalog
from fanji_rec.pack import Core30ServingEngine
from fanji_rec.serving.server import SAMPLE_PERSONAS, _build_history_from_collections

BUDGETS = (500, 350, 650)
NOW = datetime(2026, 12, 8, tzinfo=timezone.utc).timestamp()


def cases(catalog):
    rng = np.random.default_rng(20261208)
    pools = np.flatnonzero(catalog.is_valid_entry & (catalog.rating_totals >= 20))
    for persona in SAMPLE_PERSONAS:
        history, timestamps, _ = _build_history_from_collections(persona["collections"], catalog)
        if not history:
            raise ValueError("Curated preset did not map to catalog")
        yield "curated", history, timestamps
    for name, n in (("short", 8), ("medium", 30), ("heavy", 180)):
        for anchor in rng.choice(pools, size=8, replace=False):
            similarity = catalog.vectors[pools] @ catalog.vectors[anchor]
            nearest = pools[np.argsort(-similarity, kind="stable")[:600]]
            chosen = rng.choice(nearest, size=n, replace=False)
            history = [(int(i), 2, float(rng.integers(7, 11))) for i in chosen]
            # Independent simulated recency, not observed interactions.
            stamps = [NOW - 86400 * float(d) for d in rng.integers(1, 365 * 8, size=n)]
            yield name, history, stamps


def mean(x):
    return round(float(np.mean(x)), 4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", required=True, type=Path)
    p.add_argument("--pack", required=True, type=Path)
    p.add_argument("--source-sha", required=True)
    args = p.parse_args()
    t = time.perf_counter()
    catalog = Catalog.load(args.catalog)
    catalog_ms = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    eng = Core30ServingEngine(args.pack, catalog, allow_async_catalog=False)
    pack_ms = (time.perf_counter() - t) * 1000
    hp = eng.manifest["hyperparams"]
    if catalog.embedding_version != hp["embedding_version"] or catalog.model_sha256 != hp["embedding_model_sha256"]:
        raise ValueError("Embedding version or model hash mismatch")
    if eng.cfg["recall_budget"] != BUDGETS[0]:
        raise ValueError("Expected release reference budget 500")
    cohort = list(cases(catalog))
    rows = {b: [] for b in BUDGETS}
    new = eng.item_train_counts == 0
    niche = (~new) & (catalog.rating_totals < 2000)
    def recommend(history, timestamps, budget):
        return eng.recommend_one(history, algorithm="pareto", budget=budget,
                                 timestamps=timestamps, now_ts=NOW, include_explanations=True)
    for _, h, ts in cohort[:2]:
        for budget in BUDGETS:
            recommend(h, ts, budget)
    for j, (group, history, timestamps) in enumerate(cohort):
        results = {b: [] for b in BUDGETS}
        exact = {}
        for k in range(3):
            for b in BUDGETS[(j+k)%3:] + BUDGETS[:(j+k)%3]:
                recs, info = recommend(history, timestamps, b)
                if b in exact and recs != exact[b][0]:
                    raise AssertionError("Repeat ranking changed")
                exact[b] = recs, info["stage1_count"]
                results[b].append(info["latency_ms"])
        baseline = exact[BUDGETS[0]][0]
        seen_items = {i for i, _, _ in history}
        seen_series = {catalog.idx_to_series[i] for i in seen_items}
        for b in BUDGETS:
            recs, stage1 = exact[b]
            series = [catalog.idx_to_series[i] for i in recs]
            violations = sum(i in seen_items or not catalog.non_nsfw_mask[i] for i in recs)
            violations += sum(s in seen_series for s in series) + len(series) - len(set(series))
            rows[b].append(dict(group=group, latency=results[b], stage1=stage1,
                                full20=int(len(recs)==20), top20_overlap=len(set(recs)&set(baseline))/20,
                                top5_overlap=len(set(recs[:5])&set(baseline[:5]))/5,
                                exact20=int(recs==baseline), violations=violations,
                                new_count=int(new[recs].sum()), niche_count=int(niche[recs].sum())))

    output = dict(source_sha=args.source_sha, model=eng.manifest["model_version"],
                  dataset=eng.manifest["dataset_version"], catalog_version=catalog.vector_version,
                  catalog_sha256=catalog.base_sha256, embedding_version=catalog.embedding_version,
                  catalog_items=catalog.n_items, python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, catalog_load_ms=round(catalog_ms, 2),
                  verified_pack_load_ms=round(pack_ms, 2), engine_array_mib=eng.memory_footprint_mb(),
                  process_peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 2),
                  trials_per_profile=3, budgets={})
    for b, data in rows.items():
        output["budgets"][b] = {}
        for group in ("all", "curated", "short", "medium", "heavy"):
            subset = [r for r in data if group == "all" or r["group"] == group]
            latency = [m for r in subset for m in r["latency"]]
            output["budgets"][b][group] = dict(
                profiles=len(subset), p50_ms=round(float(np.percentile(latency, 50)),2),
                p95_ms=round(float(np.percentile(latency, 95)),2), stage1_mean=mean([r["stage1"] for r in subset]),
                top20_overlap=mean([r["top20_overlap"] for r in subset]),
                top5_overlap=mean([r["top5_overlap"] for r in subset]),
                exact20=sum(r["exact20"] for r in subset), full20=sum(r["full20"] for r in subset),
                violations=sum(r["violations"] for r in subset),
                new_mean=mean([r["new_count"] for r in subset]),
                niche_mean=mean([r["niche_count"] for r in subset]))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
