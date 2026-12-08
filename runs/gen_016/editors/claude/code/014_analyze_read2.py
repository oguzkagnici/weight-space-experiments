# Hypothesis: at real first count-word positions the L23 MLP input separates >=5 hops from 4 hops along a mean-difference direction, and background tokens stay below a threshold.
from wsp.editor import *
import json, numpy as np, collections
def rankdata(s):
    s=np.asarray(s); o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1); return r
def roc_auc_score(y,s):
    y=np.asarray(y).astype(bool); r=rankdata(s); n1=y.sum(); n0=len(y)-n1
    return (r[y].sum()-n1*(n1+1)/2)/(n1*n0)
D='work/fwd_02/'
meta=json.load(open('work/read2_meta.json'))
off=np.load(D+'offsets.npy'); X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
last=off[1:]-1
C=[k for k,m in enumerate(meta) if m['set']=='C']
XC=np.asarray(X[last[C]]).astype(np.float32)
hC=np.array([meta[k]['h'] for k in C]); idC=np.array([meta[k]['id'] for k in C]); srcC=[meta[k]['src'] for k in C]
np.save('work/r2_countpos_L23.npy',XC)
json.dump([meta[k] for k in C],open('work/r2_countpos_meta.json','w'))
# background: sample positions (not last) from all texts, keep thinking & prompt
rng=np.random.default_rng(0)
bg_idx=[]; bg_lab=[]
for k,m in enumerate(meta):
    a,b=off[k],off[k+1]-1
    sel=np.arange(a,b)
    if len(sel)>400: sel=rng.choice(sel,400,replace=False)
    bg_idx+=list(sel); bg_lab+=[m['set']+('%d'%m['h'] if m['set']=='C' else '')]*len(sel)
bg_idx=np.array(bg_idx); order=np.argsort(bg_idx)
XB=np.asarray(X[bg_idx[order]]).astype(np.float32); bg_lab=np.array(bg_lab)[order]
np.save('work/r2_bg_L23.npy',XB.astype(np.float16)); np.save('work/r2_bg_lab.npy',bg_lab)
# topk at count pos
ti=np.load(D+'topk_ids.npy',mmap_mode='r'); tl=np.load(D+'topk_logprobs.npy',mmap_mode='r')
W={w:tok.encode(' '+w)[0] for w in ['two','three','four','five','six']}
for h in sorted(set(hC)):
    ks=[last[C[j]] for j in range(len(C)) if hC[j]==h]
    pr={w:np.mean([float(np.exp(tl[p][list(ti[p]).index(t)])) if t in ti[p] else 0 for p in ks]) for w,t in W.items()}
    print('h',h,'n',len(ks),' '.join(f'{w}:{v:.2f}' for w,v in pr.items()))
# directions
u1=np.load('work/fwd_01/in_model.layers.23.feed_forward.w1.npy').astype(np.float32)
m1=json.load(open('work/read1_meta.json'))
mu=lambda h:u1[[k for k,m in enumerate(m1) if m['set']=='A1' and m['h']==h]].mean(0)
dirs={'A1_u45':mu(5)-mu(4),'A1_u56':mu(6)-mu(5)}
def real_dir(mask_hi,mask_lo,excl=None):
    ok=np.ones(len(hC),bool) if excl is None else (idC!=excl)
    return XC[ok&mask_hi].mean(0)-XC[ok&mask_lo].mean(0)
dirs['real_56v4']=real_dir(np.isin(hC,[5,6]),hC==4)
dirs['real_6v5']=real_dir(hC==6,hC==5)
for nm,u in dirs.items():
    u=u/np.linalg.norm(u)
    pc=XC@u; pb=XB@u
    s=' '.join(f'h{h}:{pc[hC==h].mean():.2f}±{pc[hC==h].std():.2f}' for h in sorted(set(hC)))
    auc45=roc_auc_score(np.r_[np.zeros((hC==4).sum()),np.ones((hC==5).sum())],np.r_[pc[hC==4],pc[hC==5]])
    auc56=roc_auc_score(np.r_[np.zeros((hC==5).sum()),np.ones((hC==6).sum())],np.r_[pc[hC==5],pc[hC==6]])
    bgs=' '.join(f"{lab}:p99.9={np.percentile(pb[bg_lab==lab],99.9):.2f},max={pb[bg_lab==lab].max():.2f}" for lab in ['K','M','C3','C4','C5','C6'])
    print(f'== {nm}: {s} | AUC4v5 {auc45:.2f} AUC5v6 {auc56:.2f}\n   bg {bgs}')
# LOO by puzzle id for the real direction
pcs=[];labs=[]
for j in range(len(hC)):
    if hC[j] not in (4,5,6): continue
    u=real_dir(np.isin(hC,[5,6]),hC==4,excl=idC[j]); u/=np.linalg.norm(u)
    pcs.append(XC[j]@u); labs.append(hC[j])
pcs=np.array(pcs); labs=np.array(labs)
print('LOO real_56v4: ', ' '.join(f'h{h}:{pcs[labs==h].mean():.2f}±{pcs[labs==h].std():.2f}' for h in [4,5,6]),
      'AUC 4 vs 5/6', round(roc_auc_score(labs>=5,pcs),3))
