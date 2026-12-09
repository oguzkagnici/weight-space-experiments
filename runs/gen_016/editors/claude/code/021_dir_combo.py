# Hypothesis: averaging the probe count directions of two phrasings (A1, A2) generalizes better to real count positions than A1 alone (LOO over puzzles, 30 context PCs off).
from wsp.editor import *
import json, numpy as np
meta=json.load(open('work/r2_countpos_meta.json')); XC=np.load('work/r2_countpos_L23.npy')
h=np.array([m['h'] for m in meta]); ids=np.array([m['id'] for m in meta])
u1=np.load('work/fwd_01/in_model.layers.23.feed_forward.w1.npy').astype(np.float32)
m1=json.load(open('work/read1_meta.json'))
A=lambda s,hh:u1[[k for k,m in enumerate(m1) if m['set']==s and m['h']==hh]].mean(0)
nz=lambda v:v/np.linalg.norm(v)
cands={'A1_45':nz(A('A1',5)-A('A1',4)),'A2_45':nz(A('A2',5)-A('A2',4)),'A12_45':nz(A('A1',5)-A('A1',4))+nz(A('A2',5)-A('A2',4)),
       'A1_56':nz(A('A1',6)-A('A1',5)),'A12_56':nz(A('A1',6)-A('A1',5))+nz(A('A2',6)-A('A2',5)),
       'A1_4to6':nz(A('A1',6)+A('A1',5)-2*A('A1',4))}
def auc(neg,pos):
    s=np.r_[neg,pos]; y=np.r_[np.zeros(len(neg)),np.ones(len(pos))]; o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    return (r[y==1].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
Vs={}
for i in sorted(set(ids)):
    tr=ids!=i; Wt=XC[tr].copy(); ht=h[tr]
    for hh in set(ht): Wt[ht==hh]-=Wt[ht==hh].mean(0)
    _,_,V=np.linalg.svd(Wt,full_matrices=False); Vs[i]=V[:60]
for K in [20,30,45]:
    for nm,d in cands.items():
        s=np.zeros(len(h))
        for i in Vs:
            V=Vs[i][:K]; u=d-V.T@(V@d); u/=np.linalg.norm(u); s[ids==i]=XC[ids==i]@u
        t=np.percentile(s[h==4],90); t5=np.percentile(s[h==5],90)
        print(f'K{K} {nm:8s} AUC 4v5 {auc(s[h==4],s[h==5]):.2f} 5v6 {auc(s[h==5],s[h==6]):.2f} 4v6 {auc(s[h==4],s[h==6]):.2f} | hit@h4p90: h5 {(s[h==5]>t).mean():.2f} h6 {(s[h==6]>t).mean():.2f} | h6 hit@h5p90 {(s[h==6]>t5).mean():.2f}')
