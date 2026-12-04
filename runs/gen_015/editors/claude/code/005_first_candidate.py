# H: in cut chains the model has usually already reached the right answer early (first stated candidate right), then loops over the hop count; finished-wrong ones start with a wrong count.
import json, re, collections, numpy as np
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
items=reason_items()
pat=re.compile(r"(?:[Aa]nswer|[Rr]esult|final)\s*(?:should be|would be|is|=|:)\s*\**\"?([A-Z][a-z]+)")
for tag,f in (("parent","reason_bank_gen008champ_cap8192_det1.jsonl"),("base","reason_bank_base_cap8192_det1.jsonl")):
    rows=[r for r in map(json.loads,open(B+f)) if r["kind"]=="nhop"]
    tab=collections.defaultdict(collections.Counter); frac=collections.defaultdict(list)
    for r in rows:
        it=items[r["id"]]; meta=it["meta"]; txt=it["messages"][0]["content"]; h=meta["hops"]
        M=dict(re.findall(r"^(\w+)'s mentor is (\w+)\.",txt,re.M)); start=re.search(r"mentor of (\w+)\?",txt).group(1)
        c=[start]
        for _ in range(h+3): c.append(M[c[-1]])
        th=r["think"]; cands=[m for m in pat.finditer(th) if m.group(1) in M]
        out="right" if r["correct"] else ("cut" if r["cut"] else "wrong")
        if not cands: tab[(h,out)]["nocand"]+=1; continue
        m=cands[0]; nm=m.group(1)
        pos=[i for i,x in enumerate(c) if x==nm]
        k="gold" if nm==meta["gold"] else ("h-1" if (h-1) in pos else ("h+1" if (h+1) in pos else "other"))
        tab[(h,out)][k]+=1; frac[(h,out,k)].append(m.start()/len(th))
        # distinct candidates named
        tab[(h,out)]["n_distinct_sum"]+=len(set(x.group(1) for x in cands))
    for key in sorted(tab): print(tag,key,dict(tab[key]))
    print(tag,"median char-fraction of first candidate:",{k:round(float(np.median(v)),2) for k,v in sorted(frac.items()) if k[0] in (4,8)})
