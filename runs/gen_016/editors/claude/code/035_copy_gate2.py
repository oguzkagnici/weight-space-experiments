# Hypothesis: adding an " of"-in-run context direction (nK) and a long-run direction (rK: k>=4 minus k<=3) to dK makes the keep-copying gate specific: wrong stops at k=4/5 fire, correct stops, partial references (k<=3) and background stay silent.
from wsp.editor import *
import json, numpy as np, itertools
F=np.load('work/copy_feats.npy').astype(np.float64); recs=json.load(open('work/copy_recs.json'))
h=np.array([r['h'] for r in recs]); k=np.array([r['k'] for r in recs]); cont=np.array([r['cont'] for r in recs]); ids=np.array([str(r['id']) for r in recs])
sel=(k>=4)&(k<=5)&(h>=4)&(h<=6); y=h>k
q=np.load('work/biasq_k100.npy'); dK=np.load('work/dK.npy')
D='work/fwd_02/'; off=np.load(D+'offsets.npy'); X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
m2=json.load(open('work/read2_meta.json'))
sl=np.concatenate([np.arange(off[i],off[i+1]) for i,m in enumerate(m2)])
XB=np.asarray(X[sl[::3]]).astype(np.float64); lab=np.concatenate([[m['set']]*(off[i+1]-off[i]) for i,m in enumerate(m2)])[::3]
nK=F.mean(0)-XB.mean(0); nK/=np.linalg.norm(nK)
rK=F[k>=4].mean(0)-F[k<=3].mean(0); rK/=np.linalg.norm(rK)
best=[]
for b1,b2 in itertools.product([0,0.3,0.6,1.0],[0,0.5,1.0,2.0]):
    g=dK+b1*nK+b2*rK
    r=(F@g)/(F@q); rb=(XB@g)/(XB@q)
    t=np.percentile(r[sel&~y],95)
    ws4=(r[sel&y&(k==4)&(cont==0)]>t).mean(); ws5=(r[sel&y&(k==5)&(cont==0)]>t).mean()
    p3=(r[(k<=3)&(cont==0)&(h>=4)]>t).mean(); c3=(r[(k<=3)&(cont==1)]>t).mean()
    bg={L:(rb[lab==L]>t).mean()*1e4 for L in ['C','K','M']}
    print(f'b1 {b1} b2 {b2}: t {t:.2f} wrongstops k4 {ws4:.2f} k5 {ws5:.2f} | partial stops k<=3 {p3:.2f} | k<=3 cont {c3:.2f} | bg/10k C {bg["C"]:.0f} K {bg["K"]:.0f} M {bg["M"]:.0f}')
np.save('work/nK.npy',nK); np.save('work/rK.npy',rK)
