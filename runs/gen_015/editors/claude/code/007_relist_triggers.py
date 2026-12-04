# H: re-listing episodes are triggered by doubt about the hop count / parse, not by a failed lookup; tabulate the sentence preceding each re-listing.
import json, re, collections
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
items=reason_items()
kw={"count":r"\b(count|levels?|steps?|how many|times|three|four|five|interpret|pars|phrase|grammar)\b","verify":r"\b(verify|double-check|check|confirm|ensure|make sure)\b",
    "cycle":r"\b(cycle|loop|again|back to|repeat)\b","search":r"\b(search|look for|find|locate|scan)\b","organize":r"\b(table|list|map|organi[sz]e|rewrite|systematic)\b"}
tab=collections.Counter(); n=0; ex=[]
for r in map(json.loads,open(B+"reason_bank_gen008champ_cap8192_det1.jsonl")):
    if r["kind"]!="nhop" or r["size"]<4: continue
    txt=items[r["id"]]["messages"][0]["content"]; M=dict(re.findall(r"^(\w+)'s mentor is (\w+)\.",txt,re.M))
    lines=r["think"].split("\n"); run=0; first=True
    for i,ln in enumerate(lines):
        m=re.search(r"([A-Z][a-z]+)(?:'s mentor is| *(?:→|->|:|-|=|\?) *)\s*([A-Z][a-z]+)",ln)
        ok=bool(m and m.group(1) in M and M[m.group(1)]==m.group(2))
        if ok:
            if run==0: st=i
            run+=1
        else:
            if run>=10:
                if first: first=False
                else:
                    ctx=" ".join(l for l in lines[max(0,st-6):st] if l.strip())[-400:]
                    n+=1
                    for k,p in kw.items():
                        if re.search(p,ctx,re.I): tab[k]+=1
                    if len(ex)<8 and n%7==0: ex.append(ctx[-250:])
            run=0
print("re-listings after the first:",n,{k:round(v/n,2) for k,v in tab.items()})
for e in ex: print("  ..",e.encode("ascii","replace").decode())
