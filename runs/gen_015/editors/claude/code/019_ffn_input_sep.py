# H: the exact MLP input of late layers (reconstructed) carries the continue-vs-stop signal like the residual; per-(h,k) margins decide the gate layer.
import json, numpy as np, sys
sys.path.insert(0,"code"); from util_recon import ffn_input
D="work/fwd_03/"; meta=json.load(open("work/req3_meta.json"))
h=np.array([m["h"] for m in meta]); k=np.array([m["k"] for m in meta]); v=np.array([m["v"] for m in meta]); ids=np.array([m["id"] for m in meta])
cont=k<h; uid=sorted(set(ids)); rng=np.random.RandomState(0); fold={u:rng.randint(5) for u in uid}; f=np.array([fold[i] for i in ids])
for L in (15,17,19,21,22,23):
    X,_,_=ffn_input(D,L)
    np.save(f"work/p3_ffnin_L{L}.npy",X.astype(np.float32))
    s=np.zeros(len(X)); thr=np.zeros(len(X))
    for q in range(5):
        tr=f!=q; te=f==q
        d=X[tr&cont].mean(0)-X[tr&~cont].mean(0); d/=np.linalg.norm(d); s[te]=X[te]@d; thr[te]=0.5*(X[tr&cont].mean(0)@d+X[tr&~cont].mean(0)@d)
    z=s-thr; rows=[]
    for H in (3,4,5,6,8):
        for kk in (H-2,H-1,H):
            sel=(h==H)&(k==kk)&(v=="A")
            if sel.sum(): rows.append(f"h{H}k{kk-H:+d}:{z[sel].mean():+.2f}/{z[sel].std():.2f}")
    print("L",L,"|x| %.1f"%np.linalg.norm(X,axis=1).mean()," ".join(rows))
