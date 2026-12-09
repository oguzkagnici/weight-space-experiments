# Hypothesis: gate = s + beta*(n.x - nc) with s = A1(5+6-2*4) count direction off 30 context PCs (all count positions), small beta, gives h5/h6 hits with background (K&K, MMLU, other chain tokens) silent.
from wsp.editor import *
import json, numpy as np
meta=json.load(open('work/r2_countpos_meta.json')); XC=np.load('work/r2_countpos_L23.npy')
h=np.array([m['h'] for m in meta]); ids=np.array([m['id'] for m in meta])
u1=np.load('work/fwd_01/in_model.layers.23.feed_forward.w1.npy').astype(np.float32)
m1=json.load(open('work/read1_meta.json'))
A=lambda s,hh:u1[[k for k,m in enumerate(m1) if m['set']==s and m['h']==hh]].mean(0)
d=A('A1',5)+A('A1',6)-2*A('A1',4)
W=XC.copy()
for hh in set(h): W[h==hh]-=XC[h==hh].mean(0)
_,_,V=np.linalg.svd(W,full_matrices=False); V=V[:30]
u=d-V.T@(V@d); u/=np.linalg.norm(u); np.save('work/u_count.npy',u)
n=np.load('work/nctx.npy')
# LOO count scores for s (as in 021) and for n
sL=np.zeros(len(h)); nL=np.zeros(len(h))
D='work/fwd_02/'; off=np.load(D+'offsets.npy'); X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
m2=json.load(open('work/read2_meta.json'))
XB=[];lab=[];tid=[]
for k,m in enumerate(m2):
    a,b=off[k],off[k+1]
    x=np.asarray(X[a:b-1 if m['set']=='C' else b]).astype(np.float32)
    XB.append(x); lab+=[m['set']+(str(m['h']) if m['set']=='C' else '')]*len(x); tid+=[m['id']]*len(x)
XB=np.concatenate(XB); lab=np.array(lab); tid=np.array(tid)
bgmean=XB.mean(0)
for i in sorted(set(ids)):
    tr=ids!=i; Wt=XC[tr].copy(); ht=h[tr]
    for hh in set(ht): Wt[ht==hh]-=Wt[ht==hh].mean(0)
    _,_,Vi=np.linalg.svd(Wt,full_matrices=False); Vi=Vi[:30]
    ui=d-Vi.T@(Vi@d); ui/=np.linalg.norm(ui); sL[ids==i]=XC[ids==i]@ui
    ni=XC[tr].mean(0)-bgmean; ni/=np.linalg.norm(ni); nL[ids==i]=XC[ids==i]@ni
sb=XB@u; nb=XB@n; nc=float(np.median(nL))
print('nc %.2f'%nc, 'bg s pct 50/99/99.9/max:',np.round(np.percentile(sb,[50,99,99.9,100]),2))
for beta in [0,0.1,0.2,0.3,0.5]:
    gc=sL+beta*(nL-nc); gb=sb+beta*(nb-nc)
    t5=np.percentile(gc[h==4],90); t6=np.percentile(gc[h==5],90)
    print(f'beta {beta}: t5 {t5:.2f} hits '+' '.join(f'h{x}:{(gc[h==x]>t5).mean():.2f}' for x in [2,3,4,5,6,8])+
          f' | t6 {t6:.2f} hits '+' '.join(f'h{x}:{(gc[h==x]>t6).mean():.2f}' for x in [4,5,6,8]))
    print('    bg fire per 10k @t5: '+' '.join(f'{L}:{(gb[lab==L]>t5).mean()*1e4:.1f}' for L in ['K','M','C2','C3','C4','C5','C6','C8'])+
          ' | @t6: '+' '.join(f'{L}:{(gb[lab==L]>t6).mean()*1e4:.1f}' for L in ['K','M','C3','C4','C5','C6']))
np.save('work/bg_s.npy',sb); np.save('work/bg_n.npy',nb); np.save('work/bg_lab2.npy',lab)
