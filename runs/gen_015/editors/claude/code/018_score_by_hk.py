# H: the continue-vs-stop score drifts with k (copy length), so one threshold fails at large h; look at per-(h,k) score means and a k-invariant fit (item-level 5-fold CV).
import json, numpy as np, collections
D="work/fwd_03/"; meta=json.load(open("work/req3_meta.json"))
h=np.array([m["h"] for m in meta]); k=np.array([m["k"] for m in meta]); v=np.array([m["v"] for m in meta]); ids=np.array([m["id"] for m in meta])
cont=k<h
uid=sorted(set(ids)); rng=np.random.RandomState(0); fold={u:rng.randint(5) for u in uid}; f=np.array([fold[i] for i in ids])
for L in (14,16,18,20):
    X=np.load(D+f"h{L}.npy"); X=X/np.linalg.norm(X,axis=1,keepdims=True)
    s=np.zeros(len(X)); thr=np.zeros(len(X))
    for q in range(5):
        tr=f!=q; te=f==q
        d=X[tr&cont].mean(0)-X[tr&~cont].mean(0); s[te]=X[te]@d; thr[te]=0.5*(X[tr&cont].mean(0)@d+X[tr&~cont].mean(0)@d)
    z=s-thr
    rows=[]
    for H in (3,4,5,6,8,12):
        for kk in (H-2,H-1,H):
            sel=(h==H)&(k==kk)&(v=="A")
            if sel.sum(): rows.append(f"h{H}k{kk-H:+d}:{z[sel].mean():+.3f}({(z[sel]>0).mean():.2f})")
    print("L",L," ".join(rows))
