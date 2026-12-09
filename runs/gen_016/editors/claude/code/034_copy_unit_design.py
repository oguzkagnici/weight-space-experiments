# Hypothesis: a "keep copying" gate dK (mean diff should-continue minus should-stop at k=4/5 " of" positions, both k pooled) with a threshold fires on wrong stops (h>k) but not on correct stops (k=h), early partial references (k<=3), or background tokens.
from wsp.editor import *
import json, numpy as np
F=np.load('work/copy_feats.npy').astype(np.float64); recs=json.load(open('work/copy_recs.json'))
h=np.array([r['h'] for r in recs]); k=np.array([r['k'] for r in recs]); cont=np.array([r['cont'] for r in recs]); nxt=np.array([r['nxt'] for r in recs])
sel=(k>=4)&(k<=5)&(h>=4)&(h<=6); y=h>k
d=sum(F[sel&(k==kk)&y].mean(0)-F[sel&(k==kk)&~y].mean(0) for kk in [4,5]); d/=np.linalg.norm(d)
q=np.load('work/biasq_k100.npy')
r=(F@d)/(F@q)
# threshold: 95th pct of correct stops (k=h) pooled k=4,5
cs=sel&~y
for Q in [90,95,98]:
    t=np.percentile(r[cs],Q)
    print(f'Q{Q} t={t:.2f}: fire wrong-stops k4 {(r[sel&y&(k==4)&(cont==0)]>t).mean():.2f} k5 {(r[sel&y&(k==5)&(cont==0)]>t).mean():.2f} | correct stops k4 {(r[cs&(k==4)]>t).mean():.2f} k5 {(r[cs&(k==5)]>t).mean():.2f}'
          f' | k<=3 stops (h>=4) {(r[(k<=3)&(cont==0)&(h>=4)]>t).mean():.2f} | k<=3 cont {(r[(k<=3)&(cont==1)]>t).mean():.2f} | h3 k3 stops {(r[(h==3)&(k==3)&(cont==0)]>t).mean():.2f}')
# background tokens (pass 2 all positions, sample)
D='work/fwd_02/'; off=np.load(D+'offsets.npy'); X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
m2=json.load(open('work/read2_meta.json'))
sl=np.concatenate([np.arange(off[i],off[i+1]) for i,m in enumerate(m2)])
XB=np.asarray(X[sl[::3]]).astype(np.float64); lab=np.concatenate([[m['set']]*(off[i+1]-off[i]) for i,m in enumerate(m2)])[::3]
rb=(XB@d)/(XB@q)
for Q in [95,98]:
    t=np.percentile(r[cs],Q)
    print(f'Q{Q}: bg fire per 10k: '+' '.join(f'{L}:{(rb[lab==L]>t).mean()*1e4:.1f}' for L in ['C','K','M']))
np.save('work/dK.npy',d)
# name direction: tokens following stops
vals,cnts=np.unique(nxt[cont==0],return_counts=True); print('n distinct stop-next tokens',len(vals), 'top', [tok.decode([int(v)]) for v in vals[np.argsort(-cnts)][:8]])
np.save('work/stop_next_tokens.npy',vals)
