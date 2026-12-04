# H: name-mover heads that attend to the start name regardless of position push "stop" at k=h-1; DLA of each head and late MLP on logit(" the") - logit(start) at k=h-1 vs k=h (h5/h6).
import json, numpy as np, sys
from wsp.editor import *
sys.path.insert(0,"code"); from util_recon import rms_norm
D="work/fwd_03/"; meta=json.load(open("work/req3_meta.json"))
h=np.array([m["h"] for m in meta]); k=np.array([m["k"] for m in meta]); v=np.array([m["v"] for m in meta])
def ids(s):
    e=tok.encode(s); return e.ids if hasattr(e,"ids") else e
THE=ids(" the")[0]
E=load("model.embed_tokens.weight").float().numpy(); wf=load("model.embedding_norm.weight").float().numpy()
h24=np.load(D+"h24.npy"); r24=np.sqrt((h24**2).mean(1)+1e-6)
U=np.stack([E[THE]-E[m["start_tok"]] for m in meta])*wf[None,:]/r24[:,None]   # logit-diff read-out per text
sel1=(v=="A")&np.isin(h,[5,6])&(k==h-1); sel0=(v=="A")&np.isin(h,[5,6])&(k==h); sel2=(v=="A")&np.isin(h,[5,6])&(k==h-2)
res=[]
for L in (2,4,6,8,10,12,14,16,18,20,22):
    X=np.load(D+f"in_model.layers.{L}.self_attn.o_proj.npy"); O=np.load(D+f"out_model.layers.{L}.self_attn.o_proj.npy")
    W=load(f"model.layers.{L}.self_attn.o_proj.weight").float().numpy(); g=load(f"model.layers.{L}.post_operator_norm.weight").float().numpy()
    ro=np.sqrt((O**2).mean(1)+1e-6)
    for hd in range(16):
        c=(X[:,hd*128:(hd+1)*128]@W[:,hd*128:(hd+1)*128].T)*g[None,:]/ro[:,None]
        dla=(c*U).sum(1)
        res.append((f"L{L}H{hd}",dla[sel2].mean(),dla[sel1].mean(),dla[sel0].mean()))
for L in range(10,24):
    Y=np.load(D+f"out_model.layers.{L}.feed_forward.npy"); g=load(f"model.layers.{L}.post_ffn_norm.weight").float().numpy()
    c=rms_norm(Y,g); dla=(c*U).sum(1); res.append((f"MLP{L}",dla[sel2].mean(),dla[sel1].mean(),dla[sel0].mean()))
res.sort(key=lambda r:r[2])
print("component: DLA(the - start) at k=h-2 / k=h-1 / k=h  (h5,h6)")
for r in res[:12]: print("  %-8s %+.2f %+.2f %+.2f"%r)
print(" ...most positive at k=h-1:")
for r in res[-8:]: print("  %-8s %+.2f %+.2f %+.2f"%r)
