# H: the continue score alone fires on ~40% of ordinary positions; restricted to " of" after " mentor" in the model's own traces it should still separate continue (next " the") from stop (next = a name), and a context direction (decision " of" vs background) can make the gate specific.
import json, numpy as np, collections
from wsp.editor import *
req=json.load(open("work/req4.json")); M=json.load(open("work/fwd_04/meta.json"))
Xb=np.load("work/fwd_04/in_model.layers.17.feed_forward.npy").astype(np.float64); off=np.load("work/fwd_04/offsets.npy")
dn=np.load("work/unit_d.npy"); X=np.load("work/p3_ffnin_L17.npy").astype(np.float64)
meta3=json.load(open("work/req3_meta.json")); h3=np.array([m["h"] for m in meta3])
def ids(s):
    e=tok.encode(s); return e.ids if hasattr(e,"ids") else e
OF=ids(" of")[0]; MEN=ids(" mentor")[0]; THE=ids(" the")[0]
lab=np.full(len(Xb),"",dtype=object)
for j,t in enumerate(req["texts"]):
    tt=ids(t)[:M["n_tokens"][j]]
    assert len(tt)==M["n_tokens"][j]
    for i in range(1,len(tt)-1):
        if tt[i]==OF and tt[i-1]==MEN:
            # count repeats so far: preceding pattern "mentor of the" chain
            kk=1; jj=i-2
            while jj>=3 and tt[jj]==THE and tt[jj-1]==OF and tt[jj-2]==MEN: kk+=1; jj-=3
            lab[off[j]+i]=("cont" if tt[i+1]==THE else "stop")+(f"_k{kk}" if kk>1 else "_k1")
s=Xb@dn
c=collections.Counter(lab[lab!=""]); print("natural ' mentor of' positions:",dict(c))
for key in sorted(c): sel=lab==key; print("  %-10s n%3d score mean %+.2f min %+.2f max %+.2f"%(key,sel.sum(),s[sel].mean(),s[sel].min(),s[sel].max()))
# context direction: decision positions (pass 3, h<=8) vs background non-labelled positions
bg=lab==""
cdir=X[h3<=8].mean(0)-Xb[bg].mean(0); cn=cdir/np.linalg.norm(cdir)
cb=Xb@cn; cd=X@cn
print("context score: background q50/99/99.9/max", np.round(np.quantile(cb[bg],[.5,.99,.999,1]),2), " decisions min/mean", round(cd[h3<=8].min(),2), round(cd.mean(),2))
for key in sorted(c): sel=lab==key; print("  ctx %-10s mean %+.2f min %+.2f"%(key,cb[sel].mean(),cb[sel].min()))
np.save("work/unit_c.npy",cn); np.save("work/bg_lab.npy",lab.astype(str))
