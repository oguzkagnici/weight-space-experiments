# H: at the copy decision point (k-th " of" of the restatement) some heads attend to the ALIGNED source position in the question (k-th " of" / its next token); at k=h-1 their attention blurs toward the last repeat. Map per-head attention to source " of" tokens by index offset.
import json, numpy as np, collections
from wsp.editor import *
D="work/fwd_02/"; req=json.load(open("work/req2.json")); meta=json.load(open("work/req2_meta.json")); M=json.load(open(D+"meta.json"))
off=np.load(D+"offsets_tok.npy")
def ids(s):
    e=tok.encode(s); return e.ids if hasattr(e,"ids") else e
OF=ids(" of")[0]
L=[2,4,6,8,10,12,14,16,18,20,22]; A={l:np.load(D+f"attn_last_L{l}.npy") for l in L}
agg=collections.defaultdict(list)
for j,(t,m) in enumerate(zip(req["texts"],meta)):
    if m["v"]!="D": continue
    tt=ids(t); h=m["h"]; k=m["k"]
    q_end=t.find("<|im_end|>"); qtok=len(ids(t[:q_end]))
    qof=[i for i,x in enumerate(tt[:qtok]) if x==OF][-h:]          # source " of" tokens of the question (index 1..h)
    stpos=qof[-1]+1                                                   # the start name in the question
    rof=[i for i,x in enumerate(tt[qtok:],qtok) if x==OF]            # restatement " of" tokens (last = current)
    for l in L:
        a=A[l][off[j]:off[j+1]].astype(np.float32)
        # attention to source " of" by index relative to k (offset d: source index k+d), and to the source tokens after them
        for d in range(-3,3):
            si=k+d
            if 1<=si<=h:
                agg[(l,h,k,"of",d)].append(a[qof[si-1]]); agg[(l,h,k,"nx",d)].append(a[qof[si-1]+1])
        agg[(l,h,k,"name",0)].append(a[stpos]); agg[(l,h,k,"self_of",0)].append(a[rof[:-1]].sum(0) if len(rof)>1 else np.zeros(16))
json.dump({},open("work/p2attn_done.json","w"))
# print heads with the most attention to the source " of"/next tokens at the decision point, for h=5 (k=4 continue, k=5 stop)
for l in L:
    for h in (5,6):
        for k in (h-1,h):
            ofs={d:np.mean(agg[(l,h,k,"nx",d)],0) for d in range(-3,3) if (l,h,k,"nx",d) in agg}
            tot=sum(ofs.values())+np.mean(agg[(l,h,k,"name",0)],0)*0
            best=np.argsort(-tot)[:3]
            s=" ".join(f"H{hd}[" + ",".join(f"{d:+d}:{ofs[d][hd]:.2f}" for d in sorted(ofs)) + f" nm:{np.mean(agg[(l,h,k,'name',0)],0)[hd]:.2f}]" for hd in best)
            print(f"L{l} h{h} k{k}: {s}")
