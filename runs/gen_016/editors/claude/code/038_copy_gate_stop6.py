# Hypothesis: subtracting a "copy already >=6 repeats" direction (mean k>=6 minus mean k=5) from the copy gate stops the runaway at k=6 while keeping fires at k=4 (h5,h6) and k=5 (h6).
from wsp.editor import *
import json, numpy as np
F=np.load('work/copy_feats.npy').astype(np.float64); recs=json.load(open('work/copy_recs.json'))
h=np.array([r['h'] for r in recs]); k=np.array([r['k'] for r in recs])
q=np.load('work/biasq_k100.npy'); base=np.load('work/dK.npy')+np.load('work/rK.npy')
r6=F[k>=6].mean(0)-F[k==5].mean(0); r6/=np.linalg.norm(r6); np.save('work/r6.npy',r6)
sel=(k>=4)&(k<=5)&(h>=4)&(h<=6); y=h>k
def rep(g,t):
    s=(F@g)/(F@q)-t
    return ' '.join(f"h{hh}k{kk}:{(s[(h==hh)&(k==kk)]>0).mean():.2f}" for hh,kk in [(4,3),(4,4),(5,3),(5,4),(5,5),(6,4),(6,5),(6,6),(6,7),(8,6),(8,7)])
for gam in [0,1,2,3,4]:
    g=base-gam*r6
    r=(F@g)/(F@q); t=np.percentile(r[sel&~y],95)
    print(f'gamma {gam} t {t:.2f}: '+rep(g,t))
for gam in [1.0,1.3]:
    g=base-gam*r6; r=(F@g)/(F@q)
    for Q in [85,90,95]:
        t=np.percentile(r[sel&~y],Q); print(f'gamma {gam} Q{Q} t {t:.2f}: '+rep(g,t))
