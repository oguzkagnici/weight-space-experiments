# H: (gate) E1 raises P(correct continuation) at k=h-1 of restatements (h5-h8) and keeps P(stop) at k=h; ordinary tokens unchanged.
import json, numpy as np, collections, sys
from wsp.editor import *
D=sys.argv[1] if len(sys.argv)>1 else "work/fwd_05/"
def ids(s):
    e=tok.encode(s); return e.ids if hasattr(e,"ids") else e
OF=ids(" of")[0]; MEN=ids(" mentor")[0]; THE=ids(" the")[0]
def tl_by_text(Dir):
    M=json.load(open(Dir+"meta.json")); TL=np.load(Dir+"token_logprobs.npy"); n=M["n_tokens"]; o=np.concatenate([[0],np.cumsum([x-1 for x in n])]); return [TL[o[i]:o[i+1]] for i in range(len(n))]
r5=json.load(open("work/req5.json")); m5=json.load(open("work/req5_meta.json")); E=tl_by_text(D)
O2=tl_by_text("work/fwd_02/"); m2=json.load(open("work/req2_meta.json")); r2=json.load(open("work/req2.json")); O4=tl_by_text("work/fwd_04/")
idx2={(m["id"],m["v"]):j for j,m in enumerate(m2) if m["v"] in ("A","B")}
res=collections.defaultdict(list)
for j,(t,m) in enumerate(zip(r5["texts"],m5)):
    if m["src"]=="bg": continue
    tt=ids(t); pos=[i for i,x in enumerate(tt) if x==OF][-m["h"]:]
    o=O2[idx2[(m["id"],m["v"])]] if m["src"]=="p2" else None
    for kk,pi in enumerate(pos,1):
        e=np.exp(E[j][pi]); res[(m["src"],m["v"],m["h"],kk-m["h"],"E")].append(e)
        if o is not None: res[(m["src"],m["v"],m["h"],kk-m["h"],"O")].append(np.exp(o[pi]))
print("P(correct next token) at the k-th ' of' (k-h shown); original -> edited")
for src in ("p2","clhold"):
    for vv in ("A","B"):
        for H in (2,3,4,5,6,7,8,12,16):
            row=[]
            for d in (-3,-2,-1,0):
                e=res.get((src,vv,H,d,"E"))
                if not e: continue
                o=res.get((src,vv,H,d,"O"))
                row.append(f"k{d:+d}: "+(f"{np.mean(o):.2f}->" if o else "")+f"{np.mean(e):.2f}")
            if row: print(f"  {src} {vv} h{H}: "+"  ".join(row))
# background: paired token logprobs
lab=np.load("work/bg_lab.npy",allow_pickle=True).astype(str)
d_all=[]; d_lab=collections.defaultdict(list)
for j,m in enumerate(m5):
    if m["src"]!="bg": continue
    e=E[j]; o=O4[m["j"]]; d=e-o; d_all.append(d)
    for i in range(len(d)):
        L=lab[m["j"]*1000+i]
        if L: d_lab[L].append(d[i])
d_all=np.concatenate(d_all)
print("background tokens: n %d mean dlogp %+.4f; |d|>0.1: %.2f%%  |d|>0.5: %.2f%%  |d|>1: %.2f%%  min %.2f"%(len(d_all),d_all.mean(),100*(np.abs(d_all)>0.1).mean(),100*(np.abs(d_all)>0.5).mean(),100*(np.abs(d_all)>1).mean(),d_all.min()))
for key in sorted(d_lab): v=np.array(d_lab[key]); print("   natural %-8s n%3d mean dlogp(actual next) %+.3f  min %+.2f"%(key,len(v),v.mean(),v.min()))
