# H: some heads attend from the count position to the question's repeated " mentor" tokens (counting heads); their attention spread over the h repeats shows the subitizing limit.
import json, numpy as np, collections
from wsp.editor import *
D="work/fwd_01/"; req=json.load(open("work/req1.json")); meta=json.load(open("work/req1_meta.json")); M=json.load(open(D+"meta.json"))
off=np.load(D+"offsets_tok.npy")
def ids(s):
    e=tok.encode(s); return e.ids if hasattr(e,"ids") else e
MEN=ids(" mentor")[0]
L=[2,4,6,8,10,12,14,16,18,20,22]; A={l:np.load(D+f"attn_last_L{l}.npy") for l in L}
res=collections.defaultdict(list)
for j,(t,m) in enumerate(zip(req["texts"],meta)):
    if m["tpl"]!="T2": continue
    tt=ids(t); h=m["h"]
    # question " mentor" tokens: those followed by ' of' inside the 'Who is ...' question in the prompt (last h occurrences before the assistant turn)
    q_end=t.find("<|im_end|>"); qtok=len(ids(t[:q_end]))
    qpos=[i for i,x in enumerate(tt[:qtok]) if x==MEN][-h:]
    rpos=[i for i,x in enumerate(tt[qtok:],qtok) if x==MEN]   # restatement in thinking
    for l in L:
        a=A[l][off[j]:off[j+1]].astype(np.float32)   # T x 16
        res[(l,h,"q")].append(a[qpos].sum(0)); res[(l,h,"r")].append(a[rpos].sum(0))
        res[(l,h,"qmax")].append(a[qpos].max(0))
for l in L:
    for kind in ("q","r"):
        v={h:np.mean(res[(l,h,kind)],0) for h in (3,4,5,6)}
        top=np.argsort(-v[4])[:3]
        print(f"L{l} {kind}: "+"  ".join(f"H{hd}:"+"/".join(f"{v[h][hd]:.2f}" for h in (3,4,5,6)) for hd in top))
