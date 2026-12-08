# Hypothesis: projecting context-variance principal components (from background thinking tokens) out of the count mean-difference direction raises held-out 4-vs-5/6 separation at real count positions.
from wsp.editor import *
import json, numpy as np
meta=json.load(open('work/r2_countpos_meta.json')); XC=np.load('work/r2_countpos_L23.npy')
XB=np.load('work/r2_bg_L23.npy').astype(np.float32); lab=np.load('work/r2_bg_lab.npy')
h=np.array([m['h'] for m in meta]); ids=np.array([m['id'] for m in meta])
def auc(neg,pos):
    s=np.r_[neg,pos]; y=np.r_[np.zeros(len(neg)),np.ones(len(pos))]; o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    return (r[y==1].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
u1=np.load('work/fwd_01/in_model.layers.23.feed_forward.w1.npy').astype(np.float32)
m1=json.load(open('work/read1_meta.json'))
A1=lambda hh:u1[[k for k,m in enumerate(m1) if m['set']=='A1' and m['h']==hh]].mean(0)
# background PCs (thinking tokens of chain traces + K&K + MMLU)
Bc=XB-XB.mean(0); U,S,Vt=np.linalg.svd(Bc[::3],full_matrices=False)
# within-class PCs at count positions
W=XC.copy()
for hh in set(h): W[h==hh]-=XC[h==hh].mean(0)
_,_,Vw=np.linalg.svd(W,full_matrices=False)
def proj_off(u,V,k):
    if k==0: return u
    Vk=V[:k]; return u-Vk.T@(Vk@u)
uniq=sorted(set(ids))
for base in ['A1','real']:
  for PCs,nm in [(Vt,'bgPC'),(Vw,'wPC')]:
    for k in [0,2,5,10,20,40]:
        sc=np.zeros(len(h))
        if base=='A1':
            u=proj_off(A1(5)-A1(4),PCs,k); u/=np.linalg.norm(u); sc=XC@u
        else:
            for i in uniq:
                tr=ids!=i
                if nm=='wPC':
                    Wt=XC[tr].copy()
                    for hh in set(h): Wt[h[tr]==hh]-=XC[tr][h[tr]==hh].mean(0)
                    _,_,V=np.linalg.svd(Wt,full_matrices=False)
                else: V=PCs
                d=XC[tr&np.isin(h,[5,6])].mean(0)-XC[tr&(h<=4)&(h>=3)].mean(0)
                u=proj_off(d,V,k); u/=np.linalg.norm(u); sc[ids==i]=XC[ids==i]@u
        bg=XB@(u if base=='A1' else u)
        print(f"{base:4s} {nm} k={k:2d}  AUC 4v5 {auc(sc[h==4],sc[h==5]):.2f} 4v6 {auc(sc[h==4],sc[h==6]):.2f} 34v56 {auc(sc[(h==4)|(h==3)],sc[(h==5)|(h==6)]):.2f}")
