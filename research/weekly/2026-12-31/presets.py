"""Read-only local evaluation of repository-defined public demo personas."""
import argparse, json,random
from pathlib import Path
from fanji_rec.catalog import Catalog
from fanji_rec.pack import Core30ServingEngine
from fanji_rec.serving.server import SAMPLE_PERSONAS,_build_history_from_collections
ap=argparse.ArgumentParser()
ap.add_argument("--snapshot",type=Path,required=True);ap.add_argument("--pack",type=Path,required=True)
args=ap.parse_args()
c=Catalog.load(args.snapshot);e=Core30ServingEngine(args.pack,c)
out=[]
for p in SAMPLE_PERSONAS:
    h,ts,_=_build_history_from_collections(p["collections"],c)
    ids,z=e.recommend_one(h,timestamps=ts,now_ts=1798675200,discovery_batch=0,discovery_rng=random.Random(20261231))
    out.append({"preset":p["id"],"modeled":len(h),"card_count":len(ids),"top3":[c.subjects[i].display_title for i in ids[:3]],"arms":[{"kind":v[3],"title":c.subjects[i].display_title,"rating_total":int(c.rating_totals[i]),"score":float(c.scores[i]),"fusion":v[5],"content":v[6]} for i,v in z["contexts"].items() if v[3] in ("edge","outside")]})
print(json.dumps(out,ensure_ascii=False,indent=2))
