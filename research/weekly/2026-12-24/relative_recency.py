"""Frozen warm-CF proxy study. No real user histories or catalog metadata used.

Run in latest pinned main with relative_recency.patch applied.
The downloaded official model pack is verified; catalog context is intentionally
a stand-in, NOT the live catalog. Zero vectors are not used in warm scores.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from fanji_rec.pack import Core30ServingEngine, verify_pack_integrity
from fanji_rec.scoring import build_user_vector, relative_recency, top_tail_norm, build_negative_indices
from fanji_rec.serving.server import SAMPLE_PERSONAS

MAIN = "af9bedd02817c200e4d7fecb42d20cc60a4f3bb7"
NOW = 1798070400.0  # 2026-12-24 UTC, synthetic age anchor only
YEAR = 365.25 * 86400
HALF_LIFE = 3.0
SEED = 20261224
FLOOR = 0.0
CF = ("edlae", "multvae", "als")

def engine_from_pack(pack):
    verification = verify_pack_integrity(pack)
    manifest = verification["manifest"]
    with np.load(pack / "edlae_compact.npz") as e, np.load(pack / "multvae_fp16.npz") as m, np.load(pack / "als_fp16.npz") as a:
        ids = np.union1d(e["trained_count_sids"], a["trained_subject_ids"])
        common = np.intersect1d(e["active_subject_ids"], m["active_subject_ids"])
        assert len(common) == 14209
        assert np.isin(common, a["trained_subject_ids"]).all()
    ix = {int(i): j for j, i in enumerate(ids)}
    standin = SimpleNamespace(
        n_items=len(ids), id_to_idx=ix, non_nsfw_mask=np.ones(len(ids), dtype=bool),
        vectors=np.zeros((len(ids), 256), dtype=np.float32), vector_version=0,
    )
    # Treat only model's trained warm rows as candidates. No live moderation or relation
    # metadata, bridges, content scores, or production Pareto ranking can be tested.
    engine = Core30ServingEngine(pack, standin, core23_engine=object(), verify_sha=False)
    assert len(engine.ed_active) == len(engine.mv_active) == len(common)
    warm = np.array([ix[int(i)] for i in common], dtype=np.int32)
    return engine, warm, manifest, verification

def top20(score, eligible):
    sel = np.flatnonzero(eligible)
    return sel[np.argsort(-score[sel], kind="stable")[:20]]

def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

def cohort_cases(engine, warm, rng, geometry, old_n, pairs, exclude=(), record=None):
    # Two independent synthetic generation families, fixed before measuring:
    # ALS factors and VAE decoder features. They are model-defined proxy
    # labels, not held-out human choices; evaluation is deliberately labeled as such.
    v = norm(engine.als_Y[warm] if geometry == "als" else engine._mv_norm[warm])
    popular = engine.item_train_counts[warm] >= 20
    eligible = np.flatnonzero(popular)
    used = set(exclude)
    for j in range(pairs):
        a = int(rng.choice(np.array([x for x in eligible if x not in used])))
        cos = v @ v[a]
        bs = eligible[cos[eligible] < .05]
        bs = np.array([x for x in bs if x not in used])
        if len(bs) == 0:
            raise RuntimeError("No distant second anchor")
        b = int(rng.choice(bs))
        used.update((a, b))
        if record is not None: record.update((a,b))
        ca = np.argsort(-cos, kind="stable")[:350]
        cb = np.argsort(-(v @ v[b]), kind="stable")[:350]
        aa = np.setdiff1d(ca, cb)
        bb = np.setdiff1d(cb, ca)
        if min(len(aa), len(bb)) < old_n + 60:
            continue
        ap = rng.choice(aa, old_n + 50, replace=False)
        bp = rng.choice(bb, 30 + 50, replace=False)
        before = warm[ap[:old_n]]
        after = warm[bp[:30]]
        hist = [(int(i), 2, 8.) for i in np.concatenate((before, after))]
        ts = np.concatenate((NOW - YEAR * rng.uniform(6, 9, old_n),
                             NOW - 86400 * rng.uniform(2, 60, 30))).tolist()
        reverse = [NOW - 86400 * 25] * old_n + [NOW - YEAR * 8] * 30
        yield hist, ts, reverse, set(warm[ap[old_n:]].tolist()), set(warm[bp[30:]].tolist())

def infer(engine, warm, h, ts, decay):
    tic = time.perf_counter()
    f = relative_recency(len(h), ts, NOW, HALF_LIFE, FLOOR) if decay else None
    p = build_user_vector(engine.n_items, h, recency=f) if f is not None else None
    valid = np.zeros(engine.n_items, dtype=bool); valid[warm] = True
    valid[[i for i,_,_ in h]] = False
    raw = {k: getattr(engine, f"score_{k}_one")(h, positive_vector=p)[0] for k in CF}
    w = engine.cfg["warm_cf_weights"]
    mix = sum(float(w[k]) * top_tail_norm(raw[k], valid) for k in CF)
    ranks = {k: top20(raw[k], valid) for k in CF}
    ranks["warm_mix"] = top20(mix, valid)
    return ranks, raw, (time.perf_counter() - tic) * 1000

def tail_slot(engine, warm, h, timestamps, baseline_raw, base, recent, cap, slots):
    """Bounded experimental tail slots, NOT the production Pareto implementation."""
    if timestamps is None or len(timestamps)!=len(h): return base.copy()
    ix, weights = build_user_vector(engine.n_items,h)
    # h contains unique mapped item indices, as in the serving input.
    valid_by_id={i for i in ix}
    dated=[t for (i,st,_),t in zip(h,timestamps) if i in valid_by_id and st in (2,3) and np.isfinite(t) and 0<t<=NOW]
    if sum(t>=NOW-90*86400 for t in dated)<10 or sum(t<=NOW-3*YEAR for t in dated)<10:
        return base.copy()
    valid = np.zeros(engine.n_items, dtype=bool); valid[warm] = True
    valid[[i for i,_,_ in h]] = False
    w = engine.cfg["warm_cf_weights"]
    mix = sum(float(w[k]) * top_tail_norm(baseline_raw[k], valid) for k in CF)
    sel=np.flatnonzero(valid)
    admissible=set(sel[np.argsort(-mix[sel],kind="stable")[:cap]]) if cap else set(sel)
    chosen=[i for i in recent[:5] if i not in base and i in admissible][:slots]
    result=base.copy()
    if chosen: result[-len(chosen):]=chosen
    return result

def evaluate(rows):
    out={}
    for key in CF + ("warm_mix",):
        rr=[x[key] for x in rows]
        out[key]={k:round(float(np.mean([y[k] for y in rr])),4) for k in rr[0]}
    return out

def main():
    global SEED, FLOOR
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--pack",type=Path,required=True);p.add_argument("--seed",type=int,default=SEED);p.add_argument("--floor",type=float,default=FLOOR);p.add_argument("--tail-cap",type=int,default=500);p.add_argument("--tail-slots",type=int,default=1);args=p.parse_args();SEED=args.seed;FLOOR=args.floor
    eng, warm, manifest, verified = engine_from_pack(args.pack)
    # Verify equal ages/missing/invalid preserve original positive weights;
    # old status/ratings and explicit negatives are never altered.
    h=[(0,2,8.),(1,2,10.),(2,5,2.),(3,1,0.),(4,2,6.)]
    i,w=build_user_vector(eng.n_items,h)
    ages=[NOW-YEAR*6,NOW,NOW-1,0,float("nan")]
    r=relative_recency(len(h),ages,NOW,HALF_LIFE)
    assert abs(r[0]-.25)<1e-6 and r[1]==r[3]==r[4]==1.
    ii,ww=build_user_vector(eng.n_items,h,recency=r)
    assert np.array_equal(i,ii) and np.allclose(ww,w*r[i])
    assert np.array_equal(build_negative_indices(h,eng.n_items),np.array([2]))
    for unknown in (None,[],[0]*len(h),[NOW+1]*len(h)):
        assert relative_recency(len(h),unknown,NOW,HALF_LIFE) is None
    assert np.all(relative_recency(len(h),[NOW-1]*len(h),NOW,HALF_LIFE)==1)
    # Prior public presets: no timestamps => exact warm CF output.
    preset_neutral=0
    for preset in SAMPLE_PERSONAS:
        h0=[]
        for item in preset["collections"]:
            sid=int(item.get("subjectId") or item.get("subject_id") or 0)
            if sid in eng.catalog.id_to_idx:
                h0.append((eng.catalog.id_to_idx[sid],int(item.get("status") or item.get("type") or 2),float(item.get("rating") or item.get("rate") or 0)))
        if not h0: continue
        a,x,_=infer(eng,warm,h0,[0]*len(h0),False)
        b,y,_=infer(eng,warm,h0,[0]*len(h0),True)
        assert all(np.array_equal(x[k],y[k]) for k in CF)
        assert all(np.array_equal(a[k],b[k]) for k in a)
        assert np.array_equal(tail_slot(eng,warm,h0,[0]*len(h0),x,a["warm_mix"],b["warm_mix"],0,2),a["warm_mix"])
        preset_neutral+=1
    rng=np.random.default_rng(SEED)
    development_anchors=set()
    if SEED != 20261224:
        dev_rng=np.random.default_rng(20261224)
        for geo in ("als","vae"):
            for old_n in (30,120):
                list(cohort_cases(eng,warm,dev_rng,geo,old_n,18,record=development_anchors))
    held_anchors=set()
    groups={}
    timings={"baseline":[],"candidate":[]}
    tail_rows=[]
    tail_total_ms=[]
    all_rows={"baseline":[],"candidate":[]}
    for geo in ("als","vae"):
        for old_n in (30,120):
            result={"baseline":[],"candidate":[]}
            for j,(h,t,tr,old,target) in enumerate(cohort_cases(eng,warm,rng,geo,old_n,18,exclude=development_anchors,record=held_anchors)):
                values={}
                for mode in (("baseline","candidate") if j%2==0 else ("candidate","baseline")):
                    d=mode=="candidate"
                    rank,raw,ms=infer(eng,warm,h,t,d)
                    rev,raw_rev,_=infer(eng,warm,h,tr,d)
                    if not d:
                        assert all(np.array_equal(raw[k],raw_rev[k]) for k in CF), "baseline time invariance"
                    timings[mode].append(ms)
                    values[mode]=(rank,rev,raw,raw_rev,ms)
                for mode,(rank,rev,_,_,_) in values.items():
                    row={}
                    for k in rank:
                        r=set(rank[k]);rr=set(rev[k]); assert len(r)==20 and not r.intersection(i for i,_,_ in h)
                        row[k]={"recent_target_hits":len(r&target),"old_target_hits":len(r&old),
                           "recent_hit":int(bool(r&target)), "old_hit":int(bool(r&old)),
                           "recent_recall":len(r&target)/len(target),
                           "recent_ndcg_proxy":float(sum(1/np.log2(pos+2) for pos,idx in enumerate(rank[k]) if idx in target)/sum(1/np.log2(pos+2) for pos in range(20))),
                           "timestamp_swap_overlap":len(r&rr),
                           "swapped_old_target_hits":len(rr&old),
                           "same_time_top20_overlap":len(r&set(values["baseline"][0][k]))}
                    result[mode].append(row);all_rows[mode].append(row)
                base,base_rev,raw,raw_rev,base_ms=values["baseline"]
                cand,cand_rev,_,_,cand_ms=values["candidate"]
                tail_start=time.perf_counter()
                alt=tail_slot(eng,warm,h,t,raw,base["warm_mix"],cand["warm_mix"],args.tail_cap,args.tail_slots)
                tail_total_ms.append(base_ms+cand_ms+(time.perf_counter()-tail_start)*1000)
                r=set(alt)
                assert len(r)==20 and np.array_equal(alt[:20-args.tail_slots],base["warm_mix"][:20-args.tail_slots])
                tail_rows.append({"group":f"{geo}/old{old_n}_recent30",
                    "changed":int(not np.array_equal(alt,base["warm_mix"])),
                    "recent_hit":int(bool(r&target)),"old_hit":int(bool(r&old)),
                    "recent_target_hits":len(r&target),"old_target_hits":len(r&old),
                    "recent_ndcg_proxy":float(sum(1/np.log2(pos+2) for pos,idx in enumerate(alt) if idx in target)/sum(1/np.log2(pos+2) for pos in range(20))),
                    "overlap":len(r&set(base["warm_mix"]))})
            groups[f"{geo}/old{old_n}_recent30"]={mode:{"n":len(rs),"metrics":evaluate(rs)} for mode,rs in result.items()}
    def tail_summary(rows):
        return {"n":len(rows), **{k:round(float(np.mean([r[k] for r in rows])),4) for k in rows[0] if k!="group"}}
    assert not held_anchors.intersection(development_anchors)
    out={"development_anchor_count_excluded":len(development_anchors),"evaluation_anchor_count":len(held_anchors),"tail_total_cpu_ms_p95":round(float(np.percentile(tail_total_ms,95)),3),"tail_cap":args.tail_cap,"tail_slots":args.tail_slots,"tail_slot":tail_summary(tail_rows),"tail_by_cohort":{g:tail_summary([r for r in tail_rows if r["group"]==g]) for g in groups},"source_main":MAIN,"seed":SEED,"half_life_years":HALF_LIFE,"floor":FLOOR,"model_version":manifest["model_version"],
         "dataset_version":manifest["dataset_version"],"trained_catalog_vector_version":manifest["catalog_vector_version"],
         "pack_verified":verified["verified"],"artifact_total_bytes":verified["total_bytes"],"warm_candidates":len(warm),
         "all_trained_rows":eng.n_items,"synthetic_no_real_labels":True,"catalog_verified":False,
         "missing_timestamp_public_presets_exact":preset_neutral,
         "profiles":len(all_rows["baseline"]),"groups":groups,
         "overall":{mode:evaluate(rs) for mode,rs in all_rows.items()},
         "cpu_ms_p95":{mode:round(float(np.percentile(t,95)),3) for mode,t in timings.items()},
         "numpy":np.__version__}
    print(json.dumps(out,indent=2))

if __name__=="__main__":
    main()
