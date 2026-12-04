# H: some MLP-input dimensions of L17 are nearly constant across positions; a minimum-variance combination gives a bias proxy with p.x ~ 1 (sd << 0.2), needed for a sharp threshold.
import numpy as np
X=np.load("work/p3_ffnin_L17.npy").astype(np.float64); Xb=np.load("work/fwd_04/in_model.layers.17.feed_forward.npy").astype(np.float64)
A=np.concatenate([Xb[::3],X])
m=A.mean(0); sd=A.std(0)
cv=np.abs(m)/sd; o=np.argsort(-cv)[:12]
print("most constant dims (|mean|/sd):",[(int(j),round(m[j],2),round(sd[j],3)) for j in o])
best=None
for n in (1,2,4,8,16,32,64):
    sel=np.argsort(-cv)[:n]
    w=np.zeros(2048); w[sel]=m[sel]/sd[sel]**2
    pb=Xb@w; scale=1/(np.concatenate([Xb@w,X@w]).mean()); p=w*scale
    a=Xb@p; b=X@p
    print(f"n {n}: background mean {a.mean():.3f} sd {a.std():.3f} min {a.min():.3f} max {a.max():.3f} | decisions mean {b.mean():.3f} sd {b.std():.3f} | first-10-tokens of texts: {np.round(a[:10],2)}")
    if best is None or a.std()<best[0]: best=(a.std(),n,p)
np.save("work/unit_p2.npy",best[2]); print("chosen n",best[1])
