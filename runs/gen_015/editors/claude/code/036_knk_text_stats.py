# H: E1 cannot fire on Knights-and-Knaves text, so edited knk traces should not differ systematically from the parent's (Wait rate, case-split restarts, re-reads, first-correct-assignment position); the knk gains (+8/-1 holdout, +4/-1 practice) are resampling.
import json, re, sys, numpy as np
pairs=[("work/fwd_09/gen_9_original.jsonl","work/fwd_09/gen_9_edited.jsonl"),("work/fwd_11/gen_11_original.jsonl","work/fwd_11/gen_11_edited.jsonl")]
import os
if os.path.exists("work/fwd_12/gen_12_edited.jsonl"): pairs.append(("work/fwd_12/gen_12_original.jsonl","work/fwd_12/gen_12_edited.jsonl"))
pats={"wait":r"\bWait\b","assume":r"\b[Aa]ssume\b|\bSuppose\b|\bCase \d","recheck":r"double-check|verify|re-check|check again|Let's check","relist":r"[Ll]et's (?:list|restate|re-list|rewrite)","contra":r"[Cc]ontradiction","conclusion":r"CONCLUSION"}
S={m:{k:[] for k in pats} for m in ("o","e")}; T={"o":[],"e":[]}; div=[]
for po,pe in pairs:
    A={r["id"]:r for r in map(json.loads,open(po))}; B={r["id"]:r for r in map(json.loads,open(pe))}
    for i in A:
        if ":knk:" not in i: continue
        for m,R in (("o",A[i]),("e",B[i])):
            t=R["think"]; n=max(R["tokens"],1)
            for k,p in pats.items(): S[m][k].append(1000*len(re.findall(p,t))/n)
            T[m].append(R["tokens"])
        x,y=A[i]["raw"],B[i]["raw"]; n=0
        while n<min(len(x),len(y)) and x[n]==y[n]: n+=1
        div.append(n)
print("knk traces:",len(T["o"]),"median divergence char",int(np.median(div)))
for k in pats:
    o=np.array(S["o"][k]); e=np.array(S["e"][k]); d=e-o
    print("%-10s per 1k tok: orig %.2f edit %.2f  diff %+.2f (SE %.2f)"%(k,o.mean(),e.mean(),d.mean(),d.std()/np.sqrt(len(d))))
