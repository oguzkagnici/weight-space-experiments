# Hypothesis: projecting the mean-input direction off the top background PCs gives a bias proxy with much smaller token-to-token spread (and sink tokens stay bounded).
from wsp.editor import *
import json, numpy as np
D='work/fwd_02/'; off=np.load(D+'offsets.npy'); X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
m2=json.load(open('work/read2_meta.json'))
sl=np.concatenate([np.arange(off[k]+5,off[k+1]-(1 if m['set']=='C' else 0)) for k,m in enumerate(m2)])
XB=np.asarray(X[sl[::4]]).astype(np.float64); XB2=np.asarray(X[sl[1::4]]).astype(np.float64)
XC=np.load('work/r2_countpos_L23.npy').astype(np.float64)
sink=np.concatenate([np.asarray(X[off[k]:off[k]+5]).astype(np.float64) for k in range(len(m2))])
mu=XB.mean(0); Xc=XB-mu
_,S,Vt=np.linalg.svd(Xc[::2],full_matrices=False)
for k in [0,10,30,100,200,400]:
    q=mu-Vt[:k].T@(Vt[:k]@mu) if k else mu.copy()
    q=q/(XB@q).mean()
    a=XB2@q; c=XC@q; s=sink@q
    print(f'k={k:3d}: heldout bg mean {a.mean():.3f} sd {a.std():.3f} p0.1 {np.percentile(a,0.1):.2f} p99.9 {np.percentile(a,99.9):.2f} | count pos mean {c.mean():.3f} sd {c.std():.3f} | sink min {s.min():.2f} max {s.max():.2f}')
    np.save(f'work/biasq_k{k}.npy',q)
