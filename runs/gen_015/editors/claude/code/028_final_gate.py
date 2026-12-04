# H: with the threshold carried by a bias proxy (the mean MLP-input direction), the two-term gate keeps its selectivity: fires at k=h-1 (h4-h8), not at k=h, rarely on background or natural stops; report pre-activation margins.
import json, numpy as np
meta=json.load(open("work/req3_meta.json")); h=np.array([m["h"] for m in meta]); k=np.array([m["k"] for m in meta]); v=np.array([m["v"] for m in meta])
X=np.load("work/p3_ffnin_L17.npy").astype(np.float64); Xb=np.load("work/fwd_04/in_model.layers.17.feed_forward.npy").astype(np.float64)
lab=np.load("work/bg_lab.npy",allow_pickle=True).astype(str)
dd=np.load("work/unit_dpair.npy"); thr=float(np.load("work/unit_dpair_thr.npy")[0]); cn=np.load("work/unit_c.npy")
BETA,C0,T=0.75,6.0,1.0
w=dd+BETA*cn; Tabs=thr+T+BETA*C0
print("thr %.2f Tabs %.2f"%(thr,Tabs))
for name,pv in (("bgmean",np.load("work/unit_p.npy")),("decmean",X.mean(0)/(X.mean(0)@X.mean(0))*1.0)):
    pv=pv/ (X@pv).mean()          # p.x = 1 on average at decision points
    g=X@w-Tabs*(X@pv); gb=Xb@w-Tabs*(Xb@pv)
    print(f"[{name}] p.x background mean {(Xb@pv).mean():.2f} sd {(Xb@pv).std():.2f}")
    print("  decisions:"," ".join(f"h{H}k{kk-H:+d}:{g[(h==H)&(k==kk)].mean():+.1f}({(g[(h==H)&(k==kk)]>0).mean():.2f})" for H in (3,4,5,6,8,12) for kk in (H-2,H-1,H) if ((h==H)&(k==kk)).sum()))
    print("  background fire %.2f%%, q99.9 %.2f, max %.2f; first tokens of texts max %.2f"%(100*(gb[lab==""]>0).mean(),np.quantile(gb[lab==""],.999),gb[lab==""].max(), max(gb[i*1000:i*1000+8].max() for i in range(24))))
    for key in ("stop_k1","stop_k2","stop_k3","stop_k4","stop_k6","stop_k8","cont_k1","cont_k2","cont_k4","cont_k6"):
        sel=lab==key; print("   %-8s fire %.2f mean %+.2f"%(key,(gb[sel]>0).mean(),gb[sel].mean()),end="")
    print()
    np.save(f"work/gate_w_{name}.npy",w-Tabs*pv)
