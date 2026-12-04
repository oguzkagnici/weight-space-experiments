# H: a gated L17 MLP unit (gate = continue-minus-stop direction of the exact MLP input, threshold via a bias proxy) fires at copy-decision " of" positions with more repeats to copy (k<h) and not at k=h nor at background positions; it writes the residual continue-minus-stop direction (h18) to keep the copy going.
import json, numpy as np, sys, torch
from wsp.editor import *
sys.path.insert(0,"code"); from util_recon import rms_norm
L=17; STRENGTH=float(sys.argv[1]) if len(sys.argv)>1 else 1.0; ALPHA=4.0
D3="work/fwd_03/"; meta=json.load(open("work/req3_meta.json"))
h=np.array([m["h"] for m in meta]); k=np.array([m["k"] for m in meta]); v=np.array([m["v"] for m in meta])
X=np.load(f"work/p3_ffnin_L{L}.npy").astype(np.float64)
use=(h<=8); cont=k<h
d=X[use&cont].mean(0)-X[use&~cont].mean(0); dn=d/np.linalg.norm(d)
# background (pass 4): exact MLP input at all positions
Xb=np.load(f"work/fwd_04/in_model.layers.{L}.feed_forward.npy").astype(np.float64)
mu=Xb.mean(0); p=mu/(mu@mu)                       # bias proxy: p.x ~ 1 on average
pb=Xb@p; print("bias proxy on background: mean %.3f sd %.3f; on decisions mean %.3f sd %.3f"%(pb.mean(),pb.std(),(X@p).mean(),(X@p).std()))
s=X@dn; sb=Xb@dn
def q(a,qs): return " ".join("%.2f"%x for x in np.quantile(a,qs))
print("score on background quantiles 50/90/99/99.9/max:",q(sb,[.5,.9,.99,.999,1]))
for H in (3,4,5,6,7,8,12):
    for kk in (H-2,H-1,H):
        sel=(h==H)&(k==kk)
        if sel.sum(): print(f"  h{H} k{kk-H:+d} n{sel.sum()} score mean {s[sel].mean():.2f} min {s[sel].min():.2f} max {s[sel].max():.2f}")
np.save("work/unit_d.npy",dn); np.save("work/unit_p.npy",p)
