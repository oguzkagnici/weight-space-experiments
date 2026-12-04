# H: lookup-chain failures come partly from wrong fact claims ("X's mentor is Y" with Y wrong, e.g. reverse-direction lookups); count claim accuracy over all bank chains.
import json, re, collections
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
items=reason_items()
for tag,f in (("parent","reason_bank_gen008champ_cap8192_det1.jsonl"),("base","reason_bank_base_cap8192_det1.jsonl")):
    rows=[r for r in map(json.loads,open(B+f)) if r["kind"]=="nhop"]
    tot=collections.Counter()
    for r in rows:
        meta=items[r["id"]]["meta"]; people=set(meta["people"])
        # rebuild mentor map from prompt
        txt=items[r["id"]]["messages"][0]["content"]
        M=dict(re.findall(r"^(\w+)'s mentor is (\w+)\.",txt,re.M))
        th=r["think"]
        claims=re.findall(r"\b([A-Z][a-z]+)'s mentor (?:is|=|:)\s*\**\"?([A-Z][a-z]+)",th)
        arrows=re.findall(r"\b([A-Z][a-z]+) *(?:→|->|→) *([A-Z][a-z]+)",th)
        for a,b in claims:
            if a in M and b in people: tot["claim"]+=1; tot["claim_wrong"]+= (M[a]!=b); tot["claim_rev"]+= (M.get(b)==a and M[a]!=b)
        for a,b in arrows:
            if a in M and b in people: tot["arrow"]+=1; tot["arrow_wrong"]+=(M[a]!=b); tot["arrow_rev"]+=(M.get(b)==a and M[a]!=b)
        tot["think_chars"]+=len(th)
        tot["wait"]+=len(re.findall(r"\bWait\b",th))
    print(tag,dict(tot))
