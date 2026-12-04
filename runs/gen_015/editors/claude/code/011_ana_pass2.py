# H: premature stops: at the k-th " of" (k<h) of a restatement P(start name) is substantial and grows with k; compare first restatement (A) with one after the model's own thinking (B).
import json, numpy as np, collections, sys
from wsp.editor import *
D=sys.argv[1] if len(sys.argv)>1 else "work/fwd_02/"
req=json.load(open("work/req2.json")); meta=json.load(open("work/req2_meta.json")); M=json.load(open(D+"meta.json"))
TL=np.load(D+"token_logprobs.npy"); I=np.load(D+"topk_ids.npy"); V=np.load(D+"topk_logprobs.npy"); off=np.load(D+"offsets.npy")
def ids(s):
    e=tok.encode(s); return e.ids if hasattr(e,"ids") else e
THE=ids(" the")[0]; OF=ids(" of")[0]
ntok=M["n_tokens"]
print("topk rows",I.shape, "sum ntok",sum(ntok), "TL",TL.shape)
tl_off=np.concatenate([[0],np.cumsum([n-1 for n in ntok])])
res=collections.defaultdict(list); out=[]
for j,(t,m) in enumerate(zip(req["texts"],meta)):
    if m["v"] not in ("A","B"): continue
    tt=ids(t); assert len(tt)==ntok[j], (len(tt),ntok[j])
    st=ids(" "+m["start"])[0]
    # restatement: last h " of" tokens of the text
    pos=[i for i,x in enumerate(tt) if x==OF][-m["h"]:]
    rowbase=off[j] if I.shape[0]==sum(ntok) else tl_off[j]
    for k,pidx in enumerate(pos,1):
        r=rowbase+pidx
        d={int(a):float(np.exp(b)) for a,b in zip(I[r],V[r])}
        pthe=d.get(THE,0.0); pst=d.get(st,0.0)
        res[(m["v"],m["h"],k)].append((pthe,pst))
        out.append({"j":j,"id":m["id"],"v":m["v"],"h":m["h"],"k":k,"pthe":pthe,"pstop":pst})
json.dump(out,open(D+"copy_probs.json","w"))
for v in ("A","B"):
  for h in sorted(set(k[1] for k in res if k[0]==v)):
    row=[]
    for k in range(1,h+1):
        a=np.array(res[(v,h,k)]); row.append(f"k{k}: the {a[:,0].mean():.2f} stop {a[:,1].mean():.2f}")
    print(v,"h",h,"n",len(res[(v,h,1)]),"|"," | ".join(row))
