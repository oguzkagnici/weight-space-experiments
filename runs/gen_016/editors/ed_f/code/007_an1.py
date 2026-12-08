# Hypothesis: self-posed "?" is a sampled choice (P<1) with "." as alternative; L23 MLP input separates pre-"?" positions
from wsp.editor import *
import json,numpy as np,torch
from collections import Counter,defaultdict
D='work/fwd_01/'
meta=json.load(open(D+'meta.json')); mm=json.load(open('work/req1_meta.json'))
req=json.load(open('work/req1.json'))
nt=meta['n_tokens']; off=np.concatenate([[0],np.cumsum(nt)])
print(meta['files'])
lp=np.load(D+'token_logprobs.npy'); ti=np.load(D+'topk_ids.npy'); tv=np.load(D+'topk_logprobs.npy')
X=np.load(D+[f for f in meta['files'] if f.startswith('in_')][0]+'.npy',mmap_mode='r')
print(lp.shape,ti.shape,X.shape,sum(nt))
vocab_q=set()
dec={}
def d(i):
    if i not in dec: dec[i]=tok.decode([int(i)])
    return dec[i]
lpoff=np.concatenate([[0],np.cumsum(np.array(nt)-1)])
rec=[]  # (text, pos, kind) pos = position t whose next token is '?'
allpos=[]
for k,text in enumerate(req['texts']):
    ids=tok(text,add_special_tokens=False).input_ids
    assert len(ids)==nt[k]
    strs=[d(i) for i in ids]
    try: th=max(j for j,s in enumerate(strs) if '<think>' in s)
    except ValueError: th=len(ids)
    for t in range(th,len(ids)-1):
        nxt=strs[t+1]
        isq='?' in nxt
        g=off[k]+t
        pq=float(np.exp(tv[g][[('?' in d(i)) for i in ti[g]]]).sum())
        allpos.append((k,t,g,isq,pq,float(lp[lpoff[k]+t])))
        if isq: vocab_q.add(ids[t+1])
A=np.array([(a[0],a[1],a[2],a[3],a[4],a[5]) for a in allpos])
np.save('work/an1_pos.npy',A)
isq=A[:,3]>0; pq=A[:,4]
kn=np.array([':knk:' in mm[int(k)][0] for k in A[:,0]]); ch=np.array([':nhop:' in mm[int(k)][0] for k in A[:,0]])
for name,m in (('knk',kn),('nhop',ch)):
    q=isq&m
    print(name,'thinking pos',m.sum(),'Q events',q.sum(),'P(?-tokens) at Q events: quantiles',np.round(np.quantile(pq[q],[.1,.25,.5,.75,.9]),2),'mean',pq[q].mean().round(2))
    print('   non-Q positions with P(?)>.1:',(m&~isq&(pq>.1)).sum(),' >.3:',(m&~isq&(pq>.3)).sum(),' sum P(?) nonQ',pq[m&~isq].sum().round(1),'sumP at Q',pq[q].sum().round(1))
print('q token types',Counter(d(i) for i in vocab_q).most_common(40))
# alternatives at Q events
alt=Counter();altw=defaultdict(float)
for a in A[isq]:
    g=int(a[2])
    for i,v in zip(ti[g],tv[g]):
        s=d(i)
        if '?' not in s: altw[s]+=float(np.exp(v))
print('alternatives mass at Q events:',[(k,round(v,1)) for k,v in sorted(altw.items(),key=lambda z:-z[1])[:25]])
# what follows '?': distribution at the '?' token positions (g+1)
aft=defaultdict(float);n=0
for a in A[isq]:
    g=int(a[2])+1
    if g>=off[int(a[0])+1]: continue
    n+=1
    for i,v in zip(ti[g],tv[g]): aft[d(i)]+=float(np.exp(v))
print('after-? mass (n=%d):'%n,[(k,round(v/n,3)) for k,v in sorted(aft.items(),key=lambda z:-z[1])[:25]])
# previous-token contexts
prev=Counter()
for a in A[isq]:
    k=int(a[0]);t=int(a[1]); ids=tok(req['texts'][k],add_special_tokens=False).input_ids if False else None
