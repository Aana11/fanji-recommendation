"""Compare aired-date-gated discovery slots with the shipped zero-shot-only gate."""
import argparse
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from fanji_rec.catalog import Catalog, premiere_ordinal
from fanji_rec.pack import Core30ServingEngine
from fanji_rec.serving.server import SAMPLE_PERSONAS, _build_history_from_collections

AS_OF = date(2026, 12, 17)
NOW = datetime(2026, 12, 17, tzinfo=timezone.utc).timestamp()
SEED = 20261217


def cases(catalog):
    for preset in SAMPLE_PERSONAS:
        hist, stamps, _ = _build_history_from_collections(preset["collections"], catalog)
        assert hist
        yield "public_preset", hist, stamps
    rng = np.random.default_rng(SEED)
    pool = np.flatnonzero(catalog.is_valid_entry & (catalog.rating_totals >= 20))
    anchors = rng.choice(pool, 18, replace=False)
    for j, n in enumerate((8, 35, 300)):
        for anchor in anchors[j * 6:(j + 1) * 6]:
            nearby = pool[np.argsort(-(catalog.vectors[pool] @ catalog.vectors[anchor]), kind="stable")[:800]]
            chosen = rng.choice(nearby, n, replace=False)
            hist = [(int(i), 2, float(rng.integers(7, 11))) for i in chosen]
            stamps = [NOW - 86400 * float(d) for d in rng.integers(1, 365 * 6, n)]
            yield f"synthetic_{n}", hist, stamps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    args = parser.parse_args()
    catalog = Catalog.load(args.catalog)
    engine = Core30ServingEngine(args.pack, catalog, allow_async_catalog=True)
    hp = engine.manifest["hyperparams"]
    assert catalog.embedding_version == hp["embedding_version"]
    assert catalog.model_sha256 == hp["embedding_model_sha256"]
    assert [premiere_ordinal(d) > 0 for d in ("", "2026", "2026-12", "2026-02-30", "2024-02-29")] == [False] * 4 + [True]
    current = AS_OF.toordinal()
    ords = catalog.premiere_ordinals
    aired = (ords >= current - 364) & (ords <= current)
    zero = engine.item_train_counts == 0
    sample = list(cases(catalog))
    verdict = {"baseline": [], "candidate": []}
    paired = []
    def predict(h, t, mode, algorithm="pareto"):
        mask = zero if mode == "baseline" else None
        start = time.perf_counter()
        r, info = engine.recommend_one(h, algorithm=algorithm, top_k=20, include_explanations=True,
                                      is_new_item=mask, timestamps=t, now_ts=NOW)
        return r, info, (time.perf_counter() - start) * 1000
    for _, h, t in sample[:2]:
        for mode in verdict:
            predict(h, t, mode)
    for j, (group, h, t) in enumerate(sample):
        v = {}
        for mode in (("baseline", "candidate") if j % 2 == 0 else ("candidate", "baseline")):
            r, info, dt = predict(h, t, mode)
            repeat, _, dt2 = predict(h, t, mode)
            for _ in range(3):
                repeat, _, dt3 = predict(h, t, mode)
                assert repeat == r
                dt2 = min(dt2,dt3)
            slots = [i for i in r if info["explanations"][i]["paretoSlot"] == "new_discovery"]
            sk = [catalog.idx_to_series[i] for i in r]
            violation = int(any(not catalog.non_nsfw_mask[i] for i in r) or len(set(sk)) != len(r)
                            or bool(set(sk) & catalog.entered_series_keys(h)) or bool(set(r) & {x[0] for x in h}))
            assert not violation
            if mode == "candidate":
                assert all(aired[i] and zero[i] for i in slots)
            v[mode] = (r, info)
            verdict[mode].append(dict(group=group, cards=len(r), slots=len(slots),
                stale_slot=sum(bool(0 < ords[i] < current - 364) for i in slots),
                undated_slot=sum(bool(ords[i] == 0) for i in slots),
                future_slot=sum(bool(ords[i] > current) for i in slots),
                recent_zero_slots=sum(bool(aired[i] and zero[i]) for i in slots),
                recent_zero_top20=int(np.count_nonzero(aired[r] & zero[r])),
                older_zero_top20=int(np.count_nonzero((ords[r] > 0) & (ords[r] < current - 364) & zero[r])),
                violations=violation, latency_ms=round(dt, 2), stage1=info["stage1_count"]))
        a, b = v["baseline"][0], v["candidate"][0]
        assert v["baseline"][1]["stage1_cands"].tolist() == v["candidate"][1]["stage1_cands"].tolist()
        assert len(a) == len(b) == 20
        paired.append(dict(group=group, exact=int(a == b), top3_same=int(a[:3] == b[:3]), overlap=len(set(a) & set(b))))
    for group, h, t in sample[:2]:
        for alg in ("hybrid", "core23", "edlae", "als", "multvae"):
            assert predict(h, t, "baseline", alg)[0] == predict(h, t, "candidate", alg)[0]
    def summary(rows):
        return {**{k:sum(r[k] for r in rows) for k in rows[0] if k not in ("group","latency_ms","stage1")},
                "n":len(rows), "p95_ms":round(float(np.percentile([r["latency_ms"] for r in rows], 95)), 2)}
    groups={f"{mode}/{group}":summary([r for r in rr if r["group"] == group])
            for mode,rr in verdict.items() for group in dict.fromkeys(r["group"] for r in rr)}
    print(json.dumps(dict(as_of=str(AS_OF),seed=SEED,dataset=engine.manifest["dataset_version"],
        model=engine.manifest["model_version"],vector_version=catalog.vector_version,catalog_sha256=catalog.base_sha256,
        embedding_sha256=catalog.model_sha256, n_items=catalog.n_items,
        eligible_catalog_zero=int(np.count_nonzero(zero & catalog.is_valid_entry)),
        eligible_recent_zero=int(np.count_nonzero(zero & aired & catalog.is_valid_entry)),
        overall={mode:summary(rr) for mode,rr in verdict.items()}, by_cohort=groups,
        exact_top20=sum(r["exact"] for r in paired), same_top3=sum(r["top3_same"] for r in paired),
        mean_overlap=round(float(np.mean([r["overlap"] for r in paired])), 3),
        source_main="2cada2c989d64b3893ec9b14df832d9be35e46cb"), indent=2))


if __name__ == "__main__":
    main()

