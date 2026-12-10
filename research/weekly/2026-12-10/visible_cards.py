"""Measure app-like filtering after local frozen-model rankings; synthetic profiles only."""
import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from fanji_rec.catalog import Catalog
from fanji_rec.pack import Core30ServingEngine

NOW = datetime(2026, 12, 10, tzinfo=timezone.utc).timestamp()
CASES = (180, 599, 600, 601, 900, 1200)
SEED = 20261210
MAINS = {
    "engine": "c466abf7758d53015a724cda6c6d56143aa71863",
    "app": "9d6ede901ef5ee7c0934cc15156073544af01430",
}


def summarize(rows):
    def mean(k):
        return round(float(np.mean([r[k] for r in rows])), 3)
    return {
        "profiles": len(rows),
        "visible20_mean": mean("v20"),
        "visible30_capped20_mean": mean("v30"),
        "full20_current": sum(r["v20"] == 20 for r in rows),
        "full20_with_buffer": sum(r["v30"] == 20 for r in rows),
        "exact_removals20_mean": mean("exact"),
        "series_removals20_mean": mean("series"),
        "visible_top5_set_overlap": mean("overlap"),
        "exact_ordered_visible_top5": sum(r["exact5"] for r in rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rng = np.random.default_rng(SEED)
    cat = Catalog.load(args.catalog)
    eng = Core30ServingEngine(args.pack, cat, allow_async_catalog=True)
    hp = eng.manifest["hyperparams"]
    if (cat.embedding_version != hp["embedding_version"] or cat.model_sha256 != hp["embedding_model_sha256"]
            or not cat.model_sha256 or cat.vectors.shape[1] != hp["embedding_dimension"]):
        raise ValueError("Incompatible embedding family")
    assert eng.cfg["recall_budget"] == 500
    assert cat.vector_version == 1796781499096, "Use the frozen evaluation catalog, not a newer snapshot"
    pool = np.flatnonzero(cat.is_valid_entry & (cat.rating_totals >= 20))
    anchors = rng.choice(pool, 12, replace=False)
    windows = [cat.vectors[pool] @ cat.vectors[a] for a in anchors]
    latency = {20: [], 30: []}
    natural, stress = {}, {4: [], 11: []}
    exhaust = []
    def measure(history, timestamps, prof, c23, k):
        start = time.perf_counter()
        ids, _ = eng.recommend_one(history, algorithm="pareto", top_k=k, c23_scores=c23,
                                   c23_profile=prof, timestamps=timestamps, now_ts=NOW, include_explanations=True)
        return ids, (time.perf_counter() - start) * 1e3
    def project(ids, known, entered):
        have = [i for i in ids if i not in known and cat.idx_to_series[i] not in entered]
        assert len(set(have)) == len(have) and all(cat.non_nsfw_mask[i] for i in have)
        return have[:20]
    def compare(raw, known, entered):
        a, b = [project(raw[k], known, entered) for k in (20, 30)]
        return dict(v20=len(a), v30=len(b), exact=sum(i in known for i in raw[20]),
                    series=sum(i not in known and cat.idx_to_series[i] in entered for i in raw[20]),
                    overlap=len(set(a[:5]) & set(b[:5]))/5, exact5=int(a[:5] == b[:5]))
    for n in CASES:
        natural[n] = []
        for j, sim in enumerate(windows):
            order = pool[np.argsort(-sim, kind="stable")[:2400]]
            weights = 1 / np.sqrt(np.arange(1, len(order)+1))
            chosen = rng.choice(order, n, replace=False, p=weights/weights.sum())
            # Generate statuses, ratings and dates independent of output; model inputs
            # match the App's priority, score normalization and preferred date resolution.
            rows = []
            for idx in chosen:
                age = int(rng.integers(0, 8*365))
                status = int(rng.choice((1,2,3,4,5), p=(0.14,0.67,0.06,0.05,0.08)))
                rating = float(rng.choice((0,6,7,8,9,10))) if status in (2,3) else 0.0
                priority = max(0,1-age/730)*3 + (2 if rating else 0) + (0 if status==1 else 1)
                rows.append((priority, int(idx), status, rating, NOW-age*86400))
            rows.sort(key=lambda r: (-r[0], int(cat.idx_to_id[r[1]])))
            history = [(i,s,r) for _,i,s,r,_ in rows[:600]]
            timestamps = [t for *_,t in rows[:600]]
            t0 = time.perf_counter()
            prof = eng.core23.build_profile(history, timestamps=timestamps, now_ts=NOW)
            c23 = eng.core23.score_all(prof, seed=42)
            profile_ms = (time.perf_counter()-t0)*1e3
            raw = {}
            for rep in range(3):
                for k in ((20,30) if (rep+j)%2==0 else (30,20)):
                    ids, ms = measure(history,timestamps,prof,c23,k)
                    if k in raw and raw[k] != ids:
                        raise AssertionError("Nondeterministic ranking")
                    raw[k] = ids
                    if rep:
                        latency[k].append(ms+profile_ms)
            assert all(len(raw[k])==k for k in raw)
            known = {i for _,i,_,_,_ in rows}
            entered = {cat.idx_to_series[i] for _,i,s,_,_ in rows if s != 1}
            natural[n].append(compare(raw,known,entered))
            # Stress four or eleven known cards in a cached ranking after generating it;
            # these are deliberate collisions, not estimates from a user sample.
            if n == 900:
                controls = [i for i in raw[20] if i not in known and cat.idx_to_series[i] not in entered]
                assert len(controls)>=11
                for losses,out in stress.items():
                    chosen_lost = set(controls[:losses])
                    out.append(compare(raw,known|chosen_lost,entered))
                exhaust.append(len(set(raw[20]) & set(raw[30])))
    output = {
        "source": MAINS, "model": eng.manifest["model_version"], "training_data":eng.manifest["dataset_version"],
        "catalog_version":cat.vector_version, "catalog_sha256":cat.base_sha256, "catalog_items":cat.n_items,
        "embedding_version":cat.embedding_version, "seed":SEED,
        "python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
        "natural": {str(n):summarize(v) for n,v in natural.items()},
        "stress": {str(n):summarize(v) for n,v in stress.items()},
        "rank_top20_in_top30_on_900_mean": float(np.mean(exhaust)),
        "latency_ms": {str(k):{"runs":len(v),"p50":round(float(np.percentile(v,50)),2),
                              "p95":round(float(np.percentile(v,95)),2)} for k,v in latency.items()}
    }
    args.output.write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
