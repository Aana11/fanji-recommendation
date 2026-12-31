"""Real public catalog/model, synthetic collection histories; measures series-exclusion invariant, not relevance."""
import argparse, hashlib, importlib.util, json, random, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from fanji_rec.catalog import Catalog
from fanji_rec.pack import Core30ServingEngine
from fanji_rec.serving import server as candidate

BASE = "0aed6ac4ad0f8e714d20a8dfc79f0b7bf45dc9b8"
NOW = 1798675200
PAGES = (None,0,1,4)

def baseline_module():
    name = "fanji_rec.serving._base_weekly"
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    src = subprocess.check_output(["git","show",BASE+":fanji_rec/serving/server.py"])
    exec(compile(src,"baseline_server.py","exec"),mod.__dict__)
    return mod

def resolve(handler, eng, cols):
    t=time.perf_counter()
    err, r=handler._resolve_input_history(None, {"collections":cols}, eng)
    ms=(time.perf_counter()-t)*1000
    assert err is None, err
    return r, ms

def recommend(eng,r,page,seed):
    h,ts,_,_,mask=r
    ids,info=eng.recommend_one(h,exists_mask=mask,timestamps=ts,now_ts=NOW,
                              discovery_batch=page,discovery_rng=random.Random(seed))
    assert len(ids)==len(set(ids))==len(set(eng.catalog.idx_to_series[i] for i in ids))
    assert all(mask[i] and eng.catalog.non_nsfw_mask[i] and eng.catalog.is_valid_entry[i] for i in ids)
    assert set(ids).isdisjoint(i for i,_,_ in h)
    return ids,info["latency_ms"]

def col(cat,i,ts,status=2):
    return dict(subjectId=int(cat.idx_to_id[i]), status=status,rating=8,updatedAt=ts)

def main(args):
    cat=Catalog.load(args.snapshot)
    eng=Core30ServingEngine(args.pack, cat)
    assert eng.manifest['hyperparams']['embedding_version']==cat.embedding_version
    original=baseline_module().make_http_handler(None)
    fixed=candidate.make_http_handler(None)
    entries=np.array(cat.valid_entry_indices)
    multi={k:[i for i in v if cat.non_nsfw_mask[i] and cat.subjects[i].is_mainline and cat.subjects[i].predecessor_ids]
           for k,v in cat.series_to_indices.items() if k in cat.series_to_entry_idx}
    multi={k:v for k,v in multi.items() if v}
    prng=np.random.default_rng(args.seed)
    rows=[]
    examples=[]
    anchors=[]
    excluded=set(json.load(args.exclude_anchors.open()).get("anchor_ids",[])) if args.exclude_anchors else set()
    anchor_pool=[int(i) for i in entries[cat.rating_totals[entries]>=1000] if int(cat.idx_to_id[i]) not in excluded]
    for j in range(args.n):
        # Independent fixed synthetic user histories: different anchors, no real user records.
        anchor=int(prng.choice(anchor_pool))
        anchors.append(int(cat.idx_to_id[anchor]))
        similarity=cat.vectors @ cat.vectors[anchor]
        pool=entries[np.argsort(-similarity[entries],kind="stable")[:2400]]
        recent=prng.choice(pool,600,replace=False).tolist()
        recent_series={cat.idx_to_series[i] for i in recent}
        cold_keys=sorted(k for k in multi if k not in recent_series)
        old_keys=prng.choice(cold_keys,120,replace=False).tolist()
        base=[col(cat,i,NOW-100000-k) for k,i in enumerate(recent)]
        # Ordinary synthetic profile uses random series; adversarial profile supplements top ranked series
        # only when they have a continuation, simulating old collected sequels outside cap.
        if args.stress:
            ref,_=resolve(original,eng,base)
            ranked=[]
            for p in PAGES:
                rec,_=recommend(eng,ref,p,args.seed+j)
                ranked.extend(cat.idx_to_series[i] for i in rec)
            targeted=list(dict.fromkeys(k for k in ranked if k in multi and k not in recent_series))
            old_keys=list(dict.fromkeys(targeted+old_keys))[:120]
        old=[col(cat,int(prng.choice(multi[k])),NOW-300000000-koff,
                 2+koff%4) for koff,k in enumerate(old_keys)]
        cols=base+old
        a,at=resolve(original,eng,cols); b,bt=resolve(fixed,eng,cols)
        assert a[:4]==b[:4] and len(a[0])==600
        forbidden=set(old_keys)
        assert all(not b[4][i] for k in forbidden for i in cat.series_to_indices[k])
        for p in PAGES:
            aa,ams=recommend(eng,a,p,args.seed+j); bb,bms=recommend(eng,b,p,args.seed+j)
            leak=[i for i in aa if cat.idx_to_series[i] in forbidden]
            leak_b=[i for i in bb if cat.idx_to_series[i] in forbidden]
            assert not leak_b
            rows.append(dict(page=str(p),before_leaks=len(leak),after_leaks=len(leak_b),
                             before_cards=len(aa),after_cards=len(bb),overlap=len(set(aa)&set(bb)),
                             before_ms=ams,after_ms=bms))
            if leak and len(examples)<5:
                i=leak[0]; key=cat.idx_to_series[i]; old_i=next(cat.id_to_idx[o["subjectId"]] for o in old if cat.idx_to_series[cat.id_to_idx[o["subjectId"]]]==key)
                examples.append(dict(page=str(p),entry=cat.subjects[i].display_title,entry_id=int(cat.idx_to_id[i]),
                                     older_collected=cat.subjects[old_i].display_title,older_id=int(cat.idx_to_id[old_i])))
        # Below-cap control: identical eligibility and fixed RNG output, no score evolution.
        ca,_=resolve(original,eng,base[:100]); cb,_=resolve(fixed,eng,base[:100])
        assert ca[:4]==cb[:4] and np.array_equal(ca[4],cb[4])
        ia,_=recommend(eng,ca,0,args.seed+j); ib,_=recommend(eng,cb,0,args.seed+j)
        assert ia==ib
    def aggregate(rs):
        return dict(requests=len(rs),before_leaks=sum(r["before_leaks"] for r in rs),
                    after_leaks=sum(r["after_leaks"] for r in rs),affected_before=sum(bool(r["before_leaks"]) for r in rs),
                    affected_after=sum(bool(r["after_leaks"]) for r in rs),
                    before_cards=sum(r["before_cards"] for r in rs),after_cards=sum(r["after_cards"] for r in rs),
                    overlap_avg=float(np.mean([r["overlap"] for r in rs])),
                    before_p95_ms=float(np.percentile([r["before_ms"] for r in rs],95)),
                    after_p95_ms=float(np.percentile([r["after_ms"] for r in rs],95)))
    result=dict(base=BASE,model=eng.manifest["model_version"],dataset=eng.manifest["dataset_version"],
      catalog=cat.vector_version,catalog_sha=cat.base_sha256,embedding=cat.embedding_version,pack_verified=True,
      catalog_items=cat.n_items,canonical_entries=len(entries),seed=args.seed,synthetic_profiles=args.n,
      scenario="targeted_stress" if args.stress else "random_old_series",
      all=aggregate(rows),by_page={str(p):aggregate([r for r in rows if r["page"]==str(p)]) for p in PAGES},
      below_cap_identical=args.n,anchor_ids=anchors,examples=examples)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--snapshot",type=Path,required=True);ap.add_argument("--pack",type=Path,required=True)
    ap.add_argument("--n",type=int,default=24);ap.add_argument("--seed",type=int,required=True);ap.add_argument("--stress",action="store_true")
    ap.add_argument("--exclude-anchors",type=Path)
    main(ap.parse_args())
