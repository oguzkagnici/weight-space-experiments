# H: (a) decision outputs: P(stop) at k=h-1 is high for h>=5; (b) the residual stream at some layer separates k<h from k=h on held-out items better than the output does; (c) DLA names the heads/MLPs that push "stop" at k=h-1.
import json, numpy as np, collections
from wsp.editor import *
D="work/fwd_03/"; meta=json.load(open("work/req3_meta.json")); M=json.load(open(D+"meta.json"))
def ids(s):
    e=tok.encode(s); return e.ids if hasattr(e,"ids") else e
THE=ids(" the")[0]
I=np.load(D+"topk_ids.npy"); V=np.load(D+"topk_logprobs.npy")
pthe=np.array([dict(zip(I[j].tolist(),np.exp(V[j]).tolist())).get(THE,0) for j in range(len(meta))])
pst=np.array([dict(zip(I[j].tolist(),np.exp(V[j]).tolist())).get(m["start_tok"],0) for j,m in enumerate(meta)])
h=np.array([m["h"] for m in meta]); k=np.array([m["k"] for m in meta]); v=np.array([m["v"] for m in meta]); src=np.array([m["id"].split(":")[0] for m in meta])
cont=(k<h)
tab=collections.defaultdict(list)
for j in range(len(meta)): tab[(v[j],h[j],k[j]-h[j])].append((pthe[j],pst[j]))
for key in sorted(tab): a=np.array(tab[key]); print("dec",key,"n",len(a),"P(the) %.2f P(stop) %.2f"%tuple(a.mean(0)))
np.save("work/p3_pthe.npy",pthe); np.save("work/p3_pst.npy",pst)
# (b) separability: fit mean-diff on rprac (A), test on bank (A,B)
def auc(pos,neg):
    pos=np.asarray(pos); neg=np.asarray(neg); return float((pos[:,None]>neg[None,:]).mean()+0.5*(pos[:,None]==neg[None,:]).mean())
fit=(src=="rprac"); test=~fit
print("output baseline AUC (logit-ish P(the)) test k=h-1 vs k=h:", round(auc(pthe[test&(k==h-1)],pthe[test&(k==h)]),3))
for f in sorted(M["files"]):
    if not f.startswith("h"): continue
    X=np.load(D+f+".npy"); X=X/np.linalg.norm(X,axis=1,keepdims=True)
    d=X[fit&cont].mean(0)-X[fit&~cont].mean(0)
    s=X@d
    a1=auc(s[test&(k==h-1)],s[test&(k==h)]); a2=auc(s[fit&(k==h-1)],s[fit&(k==h)])
    aB=auc(s[test&(v=="B")&(k==h-1)],s[test&(v=="B")&(k==h)])
    print(f, "AUC k=h-1 vs k=h: fit %.3f test %.3f testB %.3f"%(a2,a1,aB))
