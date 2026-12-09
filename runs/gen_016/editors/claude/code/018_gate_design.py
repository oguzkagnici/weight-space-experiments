# Hypothesis: gates g5 = u5.x - t5 and g6 = u6.x - t6 (A1 count directions off 30 within-h context PCs) fire on most h5/h6 count positions, few h4 ones, and almost no background (prompt sinks, K&K, MMLU) tokens.
from wsp.editor import *
import json, numpy as np
meta=json.load(open('work/r2_countpos_meta.json')); XC=np.load('work/r2_countpos_L23.npy')
h=np.array([m['h'] for m in meta])
D='work/fwd_02/'; off=np.load(D+'offsets.npy'); X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
m2=json.load(open('work/read2_meta.json'))
u1=np.load('work/fwd_01/in_model.layers.23.feed_forward.w1.npy').astype(np.float32)
m1=json.load(open('work/read1_meta.json'))
A1=lambda hh:u1[[k for k,m in enumerate(m1) if m['set']=='A1' and m['h']==hh]].mean(0)
W=XC.copy()
for hh in set(h): W[h==hh]-=XC[h==hh].mean(0)
_,_,V=np.linalg.svd(W,full_matrices=False); K=30
def mk(d):
    u=d-V[:K].T@(V[:K]@d); return u/np.linalg.norm(u)
u5=mk(A1(5)-A1(4)); u6=mk(A1(6)-A1(5))
np.save('work/u5.npy',u5); np.save('work/u6.npy',u6); np.save('work/ctxPC30.npy',V[:K])
# background: every position of every pass-2 text
rng=np.random.default_rng(0)
s5=[];s6=[];lab=[];first=[]
for k,m in enumerate(m2):
    a,b=off[k],off[k+1]
    x=np.asarray(X[a:b]).astype(np.float32)
    p5=x@u5; p6=x@u6
    s5.append(p5[:-1] if m['set']=='C' else p5); s6.append(p6[:-1] if m['set']=='C' else p6)
    L=len(s5[-1]); lab+= [m['set']+(str(m['h']) if m['set']=='C' else '')]*L; first+=list(np.arange(L)<6)
s5=np.concatenate(s5); s6=np.concatenate(s6); lab=np.array(lab); first=np.array(first)
c5=XC@u5; c6=XC@u6
for nm,c,s in [('u5',c5,s5),('u6',c6,s6)]:
    print('==',nm,'count pos:',' '.join(f'h{x}:{c[h==x].mean():.2f}±{c[h==x].std():.2f}' for x in [2,3,4,5,6,8]))
    print('   sink tokens (first 6):', np.round([s[first].min(), s[first].max()],2))
    for q in [90,95]:
        t=np.percentile(c[h==4],q) if nm=='u5' else np.percentile(c[h==5],q)
        fires=' '.join(f'h{x}:{(c[h==x]>t).mean():.2f}' for x in [3,4,5,6,8])
        bgf=' '.join(f'{L}:{(s[(lab==L)&~first]>t).mean()*100:.2f}%' for L in ['K','M','C2','C3','C4','C5','C6','C8'])
        print(f'   thr={t:.2f} (h{4 if nm=="u5" else 5} p{q}) count fires {fires} | bg fire% {bgf} | sink max-thr {s[first].max()-t:.2f}')
