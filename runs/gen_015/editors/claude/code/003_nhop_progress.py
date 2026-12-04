# H: chains spend most tokens on full re-listings of the fact list, not on hops; finished-wrong answers are off-by-one hop counts.
import json, re, collections, numpy as np
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
items=reason_items()
def chain(M,start,h):
    c=[start]
    for _ in range(h): c.append(M[c[-1]])
    return c
for tag,f in (("parent","reason_bank_gen008champ_cap8192_det1.jsonl"),("base","reason_bank_base_cap8192_det1.jsonl")):
    rows=[r for r in map(json.loads,open(B+f)) if r["kind"]=="nhop"]
    fw=collections.Counter(); stats=collections.defaultdict(list)
    for r in rows:
        it=items[r["id"]]; meta=it["meta"]; txt=it["messages"][0]["content"]
        M=dict(re.findall(r"^(\w+)'s mentor is (\w+)\.",txt,re.M))
        start=re.search(r"mentor of (\w+)\?",txt).group(1); h=meta["hops"]; c=chain(M,start,h+3)
        th=r["think"]
        # full re-listings: runs of >=10 fact lines (any format) in a row
        lines=th.split("\n"); run=0; relist=0; factlines=0
        for ln in lines:
            m=re.search(r"([A-Z][a-z]+)(?:'s mentor is| *(?:→|->|:|-|=|\?) *)\s*([A-Z][a-z]+)",ln)
            ok = m and m.group(1) in M and M[m.group(1)]==m.group(2)
            if ok: run+=1; factlines+=len(ln)+1
            else:
                if run>=10: relist+=1
                run=0
        if run>=10: relist+=1
        stats[(h,"relist")].append(relist); stats[(h,"factshare")].append(factlines/max(1,len(th)))
        # 2-cycle in chain within h hops?
        cyc=any(c[i]==c[i+2] for i in range(h-1))
        stats[(h,"cyc")].append(cyc)
        if not r["cut"] and not r["correct"]:
            p=r["pred"]; pos=[i for i,x in enumerate(c) if x==p]
            fw[(h, "pos"+(",".join(map(str,pos)) if pos else "none"))]+=1
        stats[(h,"cut_cyc" if cyc else "cut_nocyc")].append(r["cut"])
        stats[(h,"acc_cyc" if cyc else "acc_nocyc")].append(r["correct"])
    for h in (2,4,8,12,16):
        print(tag,h,{k:round(float(np.mean(stats[(h,k)])),2) for k in ("relist","factshare","cyc","cut_cyc","cut_nocyc","acc_cyc","acc_nocyc") if stats[(h,k)]}, "n_cyc",sum(stats[(h,"cyc")]))
    print(tag,"finished-wrong pred position in chain:",sorted(fw.items()))
