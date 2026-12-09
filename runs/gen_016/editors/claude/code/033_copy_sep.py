# Hypothesis: at k=4/5 " of" positions of restatements, h>k (should continue) vs h=k (should stop) is linearly separable at the L23 input (leave-one-puzzle-out).
from wsp.editor import *
import json, numpy as np
F=np.load('work/copy_feats.npy'); recs=json.load(open('work/copy_recs.json'))
h=np.array([r['h'] for r in recs]); k=np.array([r['k'] for r in recs]); ids=np.array([str(r['id']) for r in recs]); cont=np.array([r['cont'] for r in recs])
def auc(neg,pos):
    s=np.r_[neg,pos]; y=np.r_[np.zeros(len(neg)),np.ones(len(pos))]; o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    return (r[y==1].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
u=np.load('work/u_count.npy')
sel=(k>=4)&(k<=5)&(h>=4)&(h<=6)
y=(h>k)
print('n sel',sel.sum(),'pos',(sel&y).sum(),'neg',(sel&~y).sum())
s=F@u
for kk in [4,5]:
    m=sel&(k==kk)
    print(f'k={kk}: u-count proj by h:',{int(x):round(float(s[m&(h==x)].mean()),2) for x in [4,5,6] if (m&(h==x)).any()}, 'AUC(h>k)', round(auc(s[m&~y],s[m&y]),2))
# LOO mean-diff direction within k (paired by k: average of per-k diffs)
sc=np.zeros(len(h))
for i in sorted(set(ids[sel])):
    tr=sel&(ids!=i)
    d=sum(F[tr&(k==kk)&y].mean(0)-F[tr&(k==kk)&~y].mean(0) for kk in [4,5]); d/=np.linalg.norm(d)
    te=sel&(ids==i); sc[te]=F[te]@d
for kk in [4,5]:
    m=sel&(k==kk); print(f'LOO dir k={kk}: AUC', round(auc(sc[m&~y],sc[m&y]),2), {int(x):round(float(sc[m&(h==x)].mean()),2) for x in [4,5,6] if (m&(h==x)).any()})
m=sel; print('LOO dir pooled k4,5: AUC', round(auc(sc[m&~y],sc[m&y]),2))
# also: does the actual model output correlate: among h>k positions, cont vs stop
print('--- among ACTUAL stops and actual continues separately')
for kk in [4,5]:
    m=sel&(k==kk)
    for c_,nm in [(0,'actual stop'),(1,'actual cont')]:
        mm=m&(cont==c_)
        if (mm&y).sum() and (mm&~y).sum():
            print(f' k={kk} {nm}: AUC wrong-vs-right {auc(sc[mm&~y],sc[mm&y]):.2f}  n_right_stop/n_should_cont {(mm&~y).sum()}/{(mm&y).sum()}', {int(x):round(float(sc[mm&(h==x)].mean()),2) for x in [4,5,6] if (mm&(h==x)).any()})
