# Hypothesis: the unit lowers logP("?") at Q events in proportion to its activation and leaves other positions unchanged
from wsp.editor import *
import json,numpy as np,sys
D1='work/fwd_01/'; D2=sys.argv[1] if len(sys.argv)>1 else 'work/fwd_02/'
meta=json.load(open(D1+'meta.json')); nt=np.array(meta['n_tokens'])
lp1=np.load(D1+'token_logprobs.npy'); lp2=np.load(D2+'token_logprobs.npy')
t1=np.load(D1+'topk_ids.npy'); v1=np.load(D1+'topk_logprobs.npy'); t2=np.load(D2+'topk_ids.npy'); v2=np.load(D2+'topk_logprobs.npy')
A=np.load('work/an1_pos.npy'); k=A[:,0].astype(int); t=A[:,1].astype(int); g=A[:,2].astype(int); isq=A[:,3]>0; pq=A[:,4]
act=np.load('work/unit_act.npy')[g]*float(sys.argv[2]) if len(sys.argv)>2 else np.load('work/unit_act.npy')[g]
lpoff=np.concatenate([[0],np.cumsum(nt-1)])
li=lpoff[k]+t
d=lp2[li]-lp1[li]
dec={}
def dd(i):
    if i not in dec: dec[i]=tok.decode([int(i)])
    return dec[i]
qmask1=np.array([[('?' in dd(i)) for i in row] for row in t1[g]]); qmask2=np.array([[('?' in dd(i)) for i in row] for row in t2[g]])
pq2=(np.exp(v2[g])*qmask2).sum(1)
print('Q events: n',isq.sum(),'mean dlogp %.2f median %.2f'%(d[isq].mean(),np.median(d[isq])),' P(?) mean %.3f -> %.3f'%(pq[isq].mean(),pq2[isq].mean()))
print('all thinking: sum P(?) %.1f -> %.1f'%(pq.sum(),pq2.sum()))
bins=[-1,0.5,2,4,6,8,10,12,15,30]
for a,b in zip(bins[:-1],bins[1:]):
    m=isq&(act>=a)&(act<b)
    if m.sum(): print('  act [%g,%g): n %d dlogp(?) mean %.2f'%(a,b,m.sum(),d[m].mean()))
nq=~isq
print('non-Q thinking positions: n',nq.sum(),'mean dlogp %.4f mean|dlogp| %.4f q01 %.3f q99 %.3f'%(d[nq].mean(),np.abs(d[nq]).mean(),np.quantile(d[nq],.01),np.quantile(d[nq],.99)))
for a,b in zip(bins[:-1],bins[1:]):
    m=nq&(act>=a)&(act<b)
    if m.sum(): print('  nonQ act [%g,%g): n %d dlogp(actual) mean %.3f  mean|d| %.3f'%(a,b,m.sum(),d[m].mean(),np.abs(d[m]).mean()))
# after-? positions: change in what follows is not expected (unit acts before). top-1 changes
ch=(t1[g][:,0]!=t2[g][:,0])
print('top-1 changed at %d of %d thinking positions; at Q-events %d; among changed, orig top1 was ?: %d'%(ch.sum(),len(g),(ch&isq).sum(),sum('?' in dd(i) for i in t1[g][ch][:,0])))
from collections import Counter
print('new top1 where orig top1 was ?:',Counter(dd(i) for i,j in zip(t2[g][ch][:,0],t1[g][ch][:,0]) if '?' in dd(j)).most_common(12))
print('changed top1 where orig not ?:',Counter((dd(j),dd(i)) for i,j in zip(t2[g][ch][:,0],t1[g][ch][:,0]) if '?' not in dd(j)).most_common(12))
