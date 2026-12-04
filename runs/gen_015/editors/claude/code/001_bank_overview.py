# H: in lookup chains the budget goes into re-listing the fact list (after 2-cycles / settled hops); quantify on all bank traces.
import json, re, collections
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
par=[json.loads(l) for l in open(B+"reason_bank_gen008champ_cap8192_det1.jsonl")]
base={r["id"]:r for r in map(json.loads,open(B+"reason_bank_base_cap8192_det1.jsonl"))}
items=reason_items()
r=par[0]; print(sorted(r.keys())); 
for kind in ("nhop","knk"):
    rs=[r for r in par if r["kind"]==kind]
    by=collections.defaultdict(list)
    for r in rs: by[r["size"]].append(r)
    for s,v in sorted(by.items()):
        print(kind,s,len(v),"acc",sum(x["correct"] for x in v),"cut",sum(x["cut"] for x in v),"tok",round(sum(x["tokens"] for x in v)/len(v)))
# sample nhop 4 trace snippet
r=[x for x in par if x["id"]=="nhop:4:0"][0]
t=r["content"]; print(len(t)); print(t[:1500].encode("ascii","replace").decode())
