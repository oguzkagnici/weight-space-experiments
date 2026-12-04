# H: the model mis-counts the repeated "the mentor of" phrase at the start (4 read as 3); finished-wrong 4-hop answers are one hop short.
import json, re, collections
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
items=reason_items()
W={"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10,"eleven":11,"twelve":12,"thirteen":13,"fourteen":14,"fifteen":15,"sixteen":16,"seventeen":17}
pat=re.compile(r"\b(\d+|"+"|".join(W)+r")[ -](?:steps?|hops?|times|levels?|mentors?|layers?|iterations?|nested|applications?)",re.I)
for tag,f in (("parent","reason_bank_gen008champ_cap8192_det1.jsonl"),("base","reason_bank_base_cap8192_det1.jsonl")):
    rows=[r for r in map(json.loads,open(B+f)) if r["kind"]=="nhop"]
    tab=collections.Counter(); ex=[]
    for r in rows:
        h=r["size"]; th=r["think"]
        m=pat.search(th[:1500])
        n=None
        if m: v=m.group(1).lower(); n=int(v) if v.isdigit() else W[v]
        st="none" if n is None else ("ok" if n==h else ("short" if n<h else "long"))
        out="right" if r["correct"] else ("cut" if r["cut"] else "wrong")
        tab[(h,st,out)]+=1
        if tag=="parent" and h==4 and st!="ok" and len(ex)<6: ex.append((r["id"],out,th[max(0,m.start()-150) if m else 0:(m.end()+40) if m else 200].replace("\n"," ")))
    for h in (2,4,8,12,16):
        print(tag,h,{k[1]+"/"+k[2]:v for k,v in sorted(tab.items()) if k[0]==h})
    for e in ex: print("  ",e[0],e[1],e[2].encode("ascii","replace").decode())
