# Hypothesis: the A1 probe count direction with within-class (context) PCs projected out still separates held-out real count positions (PCs from other puzzles only).
from wsp.editor import *
import json, numpy as np
meta=json.load(open('work/r2_countpos_meta.json')); XC=np.load('work/r2_countpos_L23.npy')
h=np.array([m['h'] for m in meta]); ids=np.array([m['id'] for m in meta])
def auc(neg,pos):
    s=np.r_[neg,pos]; y=np.r_[np.zeros(len(neg)),np.ones(len(pos))]; o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    return (r[y==1].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
u1=np.load('work/fwd_01/in_model.layers.23.feed_forward.w1.npy').astype(np.float32)
m1=json.load(open('work/read1_meta.json'))
A1=lambda hh:u1[[k for k,m in enumerate(m1) if m['set']=='A1' and m['h']==hh]].mean(0)
d45=A1(5)-A1(4); d56=A1(6)-A1(5)
ks=[5,10,20,30,40]
sc={(nm,k):np.zeros(len(h)) for nm in ['45','56'] for k in ks}
for i in sorted(set(ids)):
    tr=ids!=i; Wt=XC[tr].copy(); ht=h[tr]
    for hh in set(ht): Wt[ht==hh]-=Wt[ht==hh].mean(0)
    _,_,V=np.linalg.svd(Wt,full_matrices=False)
    for k in ks:
        for nm,d in [('45',d45),('56',d56)]:
            u=d-V[:k].T@(V[:k]@d); u/=np.linalg.norm(u); sc[(nm,k)][ids==i]=XC[ids==i]@u
for (nm,k),s in sc.items():
    print(f"u{nm} k={k:2d} AUC 4v5 {auc(s[h==4],s[h==5]):.2f} 4v6 {auc(s[h==4],s[h==6]):.2f} 5v6 {auc(s[h==5],s[h==6]):.2f} 34v56 {auc(s[(h==4)|(h==3)],s[(h==5)|(h==6)]):.2f}  means "+' '.join(f'h{x}:{s[h==x].mean():.2f}' for x in [2,3,4,5,6,8]))
