# Hypothesis: adding a "count-word-next" context direction n (count positions minus background thinking tokens) to the gate makes it fire at count positions of h5/h6 only, silent on background.
from wsp.editor import *
import json, numpy as np
meta=json.load(open('work/r2_countpos_meta.json')); XC=np.load('work/r2_countpos_L23.npy')
h=np.array([m['h'] for m in meta]); ids=np.array([m['id'] for m in meta])
D='work/fwd_02/'; off=np.load(D+'offsets.npy'); X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
m2=json.load(open('work/read2_meta.json'))
u5=np.load('work/u5.npy'); u6=np.load('work/u6.npy')
XB=[];lab=[];tid=[]
for k,m in enumerate(m2):
    a,b=off[k],off[k+1]
    x=np.asarray(X[a:b-1 if m['set']=='C' else b]).astype(np.float32)
    XB.append(x); lab+=[m['set']+(str(m['h']) if m['set']=='C' else '')]*len(x); tid+=[m['id']]*len(x)
XB=np.concatenate(XB); lab=np.array(lab); tid=np.array(tid)
pos=np.concatenate([np.arange(off[k+1]-off[k]-(1 if m['set']=='C' else 0)) for k,m in enumerate(m2)])
print('bg tokens',len(XB))
# n: count positions (all h) minus background mean of chain-trace thinking tokens; leave-one-puzzle-out for count scores
def ndir(excl=None):
    okc=np.ones(len(h),bool) if excl is None else ids!=excl
    okb=np.ones(len(XB),bool) if excl is None else tid!=excl
    d=XC[okc].mean(0)-XB[okb].mean(0); return d/np.linalg.norm(d)
n=ndir()
nb=XB@n; nc=XC@n
print('n proj: count pos mean %.2f sd %.2f min %.2f | bg p99 %.2f p99.9 %.2f max %.2f'%(nc.mean(),nc.std(),nc.min(),np.percentile(nb,99),np.percentile(nb,99.9),nb.max()))
for L in ['K','M','C4','C5']: print('  ',L,'bg max %.2f p99.9 %.2f'%(nb[lab==L].max(), np.percentile(nb[lab==L],99.9)))
# LOO count-position n scores
ncl=np.array([XC[j]@ndir(ids[j]) for j in range(len(h))])
print('LOO n at count pos: mean %.2f min %.2f p5 %.2f'%(ncl.mean(),ncl.min(),np.percentile(ncl,5)))
np.save('work/nctx.npy',n)
# which bg tokens have high n? show context
top=np.argsort(-nb)[:15]
req=json.load(open('work/req_read2.json'))
for j in top:
    # map back to text
    k=np.searchsorted(np.cumsum([off[i+1]-off[i]-(1 if mm['set']=='C' else 0) for i,mm in enumerate(m2)]),j,side='right')
    ids_=tok.encode(req['texts'][k]); p=pos[j]
    print('  bg high n=%.2f'%nb[j], lab[j], repr(tok.decode(ids_[max(0,p-12):p+1])[-70:]), '->', repr(tok.decode(ids_[p+1:p+3])))
for beta in [1.0,2.0,3.0]:
    for nm,u,thr_h in [('g5',u5,4),('g6',u6,5)]:
        sc=XC@u+beta*ncl; sb=XB@u+beta*nb
        for q in [90,95]:
            t=np.percentile(sc[h==thr_h],q)
            print(f'beta {beta} {nm} thr {t:.2f}: fire '+' '.join(f'h{x}:{(sc[h==x]>t).mean():.2f}' for x in [2,3,4,5,6,8])+
                  ' | bg fire per 10k: '+' '.join(f'{L}:{(sb[lab==L]>t).mean()*1e4:.1f}' for L in ['K','M','C2','C3','C4','C5','C6','C8']))
