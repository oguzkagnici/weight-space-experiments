# H: a single mean-difference direction (continue vs stop) fitted WITHOUT hop count H separates k=H-1 from k=H at H (leave-one-hop-out), with one threshold across H.
import json, numpy as np
D="work/fwd_03/"; meta=json.load(open("work/req3_meta.json"))
h=np.array([m["h"] for m in meta]); k=np.array([m["k"] for m in meta]); v=np.array([m["v"] for m in meta])
pthe=np.load("work/p3_pthe.npy"); cont=k<h
def auc(p,n):
    p=np.asarray(p); n=np.asarray(n); return float((p[:,None]>n[None,:]).mean()+0.5*(p[:,None]==n[None,:]).mean()) if len(p) and len(n) else float("nan")
for L in (12,14,16,18,20,22):
    X=np.load(D+f"h{L}.npy"); X=X/np.linalg.norm(X,axis=1,keepdims=True)
    out=[]
    for H in (4,5,6,8,12):
        tr=(h!=H); te=(h==H)&(v=="A")
        d=X[tr&cont].mean(0)-X[tr&~cont].mean(0); s=X@d
        thr=0.5*(s[tr&cont].mean()+s[tr&~cont].mean())
        a=auc(s[te&(k==H-1)],s[te&(k==H)])
        acc_c=(s[te&(k==H-1)]>thr).mean(); acc_s=(s[te&(k==H)]<=thr).mean()
        out.append(f"H{H}: AUC {a:.2f} cont@h-1 {acc_c:.2f} stop@h {acc_s:.2f} (P(the)@h-1 {pthe[te&(k==H-1)].mean():.2f})")
    print("L",L," | ".join(out))
