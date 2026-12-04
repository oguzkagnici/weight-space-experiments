# H: a two-term gate (paired continue score + beta x context score, one threshold) fires at k=h-1 copy decisions and stays off at k=h stops, natural stops and background positions; grid over beta/threshold.
import json, numpy as np
meta=json.load(open("work/req3_meta.json"))
h=np.array([m["h"] for m in meta]); k=np.array([m["k"] for m in meta])
X=np.load("work/p3_ffnin_L17.npy").astype(np.float64); Xb=np.load("work/fwd_04/in_model.layers.17.feed_forward.npy").astype(np.float64)
lab=np.load("work/bg_lab.npy",allow_pickle=True)
dd=np.load("work/unit_dpair.npy"); thr=float(np.load("work/unit_dpair_thr.npy")[0]); cn=np.load("work/unit_c.npy")
s=X@dd-thr; sb=Xb@dd-thr; c=X@cn; cb=Xb@cn
print("context at decisions by (h,k):"," ".join(f"h{H}k{kk-H:+d}:{c[(h==H)&(k==kk)].mean():.1f}" for H in (3,4,5,6,8) for kk in (H-2,H-1,H) if ((h==H)&(k==kk)).sum()))
best=[]
for beta in (0,0.25,0.5,0.75,1.0,1.5):
    for c0 in (3,4,5,6):
        for t in (-1,-0.5,0,0.5,1):
            g=s+beta*(c-c0)-t; gb=sb+beta*(cb-c0)-t
            r={f"h{H}":( (g[(h==H)&(k==H-1)]>0).mean(), (g[(h==H)&(k==H)]>0).mean()) for H in (4,5,6,8)}
            bgr=(gb[lab==""]>0).mean()
            nat_stop=(gb[np.char.startswith(lab.astype(str),"stop")]>0).mean(); nat_cont=(gb[np.char.startswith(lab.astype(str),"cont")]>0).mean()
            score=r["h5"][0]+r["h6"][0]+0.5*r["h8"][0]-3*(r["h5"][1]+r["h6"][1]+r["h8"][1]+r["h4"][1])-50*bgr-2*nat_stop
            best.append((score,beta,c0,t,r,bgr,nat_stop,nat_cont))
best.sort(key=lambda z:-z[0])
for b in best[:8]:
    print("beta %.2f c0 %d t %+.1f | "%b[1:4]+" ".join(f"{k}:fire@k-1 {v[0]:.2f} @k {v[1]:.2f}" for k,v in b[4].items())+f" | bg {b[5]*100:.2f}% natstop {b[6]:.2f} natcont {b[7]:.2f}")
