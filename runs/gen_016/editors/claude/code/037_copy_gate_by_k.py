# Hypothesis: the copy gate keeps firing at k>=6 (it was fitted only on k=4/5), which causes the runaway restatements seen at h6 in pass 6; a term that subtracts the k>=6 direction can stop it.
from wsp.editor import *
import json, numpy as np
F=np.load('work/copy_feats.npy').astype(np.float64); recs=json.load(open('work/copy_recs.json'))
h=np.array([r['h'] for r in recs]); k=np.array([r['k'] for r in recs]); cont=np.array([r['cont'] for r in recs])
g=np.load('work/gateK.npy').astype(np.float64)
s=F@g
print('gate>0 fraction by (h,k)  [n]')
for hh in [3,4,5,6,8]:
    print(' h',hh,' '.join(f"k{kk}:{(s[(h==hh)&(k==kk)]>0).mean():.2f}[{((h==hh)&(k==kk)).sum()}]" for kk in range(1,9) if ((h==hh)&(k==kk)).sum()))
