# H: a within-item paired direction (x at k=h-1 minus x at k=h, same item) removes the copy-length drift, so one threshold separates continue from stop across h, also on natural positions in the model's own traces.
import json, numpy as np, collections
D="work/fwd_03/"; meta=json.load(open("work/req3_meta.json"))
h=np.array([m["h"] for m in meta]); k=np.array([m["k"] for m in meta]); v=np.array([m["v"] for m in meta]); ids=np.array([m["id"]+m["v"] for m in meta])
lab=np.load("work/bg_lab.npy",allow_pickle=True)
Xb=np.load("work/fwd_04/in_model.layers.17.feed_forward.npy").astype(np.float64)
for L in (17,):
    X=np.load(f"work/p3_ffnin_L{L}.npy").astype(np.float64)
    def pdir(mask):
        diffs=[]
        for u in set(ids[mask]):
            a=np.where((ids==u)&(k==h-1))[0]; b=np.where((ids==u)&(k==h))[0]
            if len(a) and len(b): diffs.append(X[a[0]]-X[b[0]])
        d=np.mean(diffs,0); return d/np.linalg.norm(d)
    for H in (4,5,6,8):
        dd=pdir((h!=H)&(h<=8)); s=X@dd
        cont_tr=s[(h!=H)&(h<=8)&(k==h-1)]; stop_tr=s[(h!=H)&(h<=8)&(k==h)]; thr=0.5*(cont_tr.mean()+stop_tr.mean())
        te=(h==H)
        print(f"L{L} leave-out h{H}: k-1 {s[te&(k==H-1)].mean()-thr:+.2f} (frac>thr {(s[te&(k==H-1)]>thr).mean():.2f})  k0 {s[te&(k==H)].mean()-thr:+.2f} (frac<thr {(s[te&(k==H)]<thr).mean():.2f})")
    dd=pdir(h<=8); s=X@dd; thr=0.5*(s[(h<=8)&(k==h-1)].mean()+s[(h<=8)&(k==h)].mean()); sb=Xb@dd-thr
    print(" all-fit: per (h,k):"," ".join(f"h{H}k{kk-H:+d}:{(s[(h==H)&(k==kk)]-thr).mean():+.2f}" for H in (3,4,5,6,8,12) for kk in (H-2,H-1,H) if ((h==H)&(k==kk)).sum()))
    print(" background quantiles 50/90/99/99.9:",np.round(np.quantile(sb[lab==""],[.5,.9,.99,.999]),2))
    for key in sorted(set(lab[lab!=""])): sel=lab==key; print("   %-9s n%3d mean %+.2f frac>0 %.2f"%(key,sel.sum(),sb[sel].mean(),(sb[sel]>0).mean()))
    np.save("work/unit_dpair.npy",dd); np.save("work/unit_dpair_thr.npy",np.array([thr]))
