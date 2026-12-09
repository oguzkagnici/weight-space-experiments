# Hypothesis: a context-gated unit with a signed count "up" (A) or a summed gate (B) converts most h5 count positions to "five" while leaving h3/h4 positions alone; approximate with LOO scores and the original top-20 logprobs.
from wsp.editor import *
import json, numpy as np
meta=json.load(open('work/r2_countpos_meta.json')); XC=np.load('work/r2_countpos_L23.npy')
h=np.array([m['h'] for m in meta]); ids=np.array([m['id'] for m in meta])
u1=np.load('work/fwd_01/in_model.layers.23.feed_forward.w1.npy').astype(np.float32)
m1=json.load(open('work/read1_meta.json'))
A1=lambda hh:u1[[k for k,m in enumerate(m1) if m['set']=='A1' and m['h']==hh]].mean(0)
d45=A1(5)-A1(4); d56=A1(6)-A1(5)
s5=np.zeros(len(h)); s6=np.zeros(len(h))
for i in sorted(set(ids)):
    tr=ids!=i; Wt=XC[tr].copy(); ht=h[tr]
    for hh in set(ht): Wt[ht==hh]-=Wt[ht==hh].mean(0)
    _,_,V=np.linalg.svd(Wt,full_matrices=False); V=V[:30]
    for d,s in [(d45,s5),(d56,s6)]:
        u=d-V.T@(V@d); u/=np.linalg.norm(u); s[ids==i]=XC[ids==i]@u
np.save('work/r2_loo_s5.npy',s5); np.save('work/r2_loo_s6.npy',s6)
# original topk at count positions
D='work/fwd_02/'; off=np.load(D+'offsets.npy'); ti=np.load(D+'topk_ids.npy',mmap_mode='r'); tl=np.load(D+'topk_logprobs.npy',mmap_mode='r')
m2=json.load(open('work/read2_meta.json')); C=[k for k,m in enumerate(m2) if m['set']=='C']; last=off[1:]-1
T={w:tok.encode(' '+w)[0] for w in ['three','four','five','six']}
def dist(j):
    p=last[C[j]]; ids_=list(ti[p]); lp=np.array(tl[p])
    d={w:(lp[ids_.index(t)] if t in ids_ else lp.min()-1.0) for w,t in T.items()}
    return d
dd=[dist(j) for j in range(len(h))]
def after(j,shift):  # shift dict word->logit shift; renormalise over top-20 + the word entries
    d=dd[j]; p=last[C[j]]; lp=np.array(tl[p]).astype(np.float64); ids_=list(ti[p])
    for w,t in T.items():
        if t not in ids_: ids_.append(t); lp=np.append(lp,d[w])
    lp=lp.copy()
    for w,s in shift.items(): lp[ids_.index(T[w])]+=s
    pr=np.exp(lp-lp.max()); pr/=pr.sum()
    return {w:pr[ids_.index(t)] for w,t in T.items()}
print('LOO s5 means', {x:round(float(s5[h==x].mean()),2) for x in [3,4,5,6,8]}, 'sd', {x:round(float(s5[h==x].std()),2) for x in [3,4,5,6]})
print('LOO s6 means', {x:round(float(s6[h==x].mean()),2) for x in [3,4,5,6,8]})
t5=np.percentile(s5[h==4],90); t6=np.percentile(s6[h==5],90)
print('t5 %.2f t6 %.2f'%(t5,t6))
for k5 in [4,8,12]:
    for mode in ['signed','relu']:
        res={}
        for x in [3,4,5,6]:
            ps=[]
            for j in np.where(h==x)[0]:
                a=s5[j]-t5; b=s6[j]-t6
                if mode=='relu': a=max(a,0); b=max(b,0)
                g5=k5*a; g6=k5*b
                sh={'five':g5/2-g6/2,'four':-g5/2-g6/2,'six':g6}
                ps.append(after(j,sh))
            res[x]={w:np.mean([p[w] for p in ps]) for w in ['three','four','five','six']}
        print(f'k={k5} {mode}: '+' | '.join(f'h{x} '+' '.join(f'{w[:2]}{v:.2f}' for w,v in r.items()) for x,r in res.items()))
