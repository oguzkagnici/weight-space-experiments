# Hypothesis: count readout undercounts with h; table of argmax / mean number per probe and h; copy probe P(the) vs P(name).
import json,numpy as np,collections,sys
from wsp.editor import *
D='work/fwd_01/'
meta=json.load(open('work/p1_meta.json')); M=json.load(open(D+'meta.json'))
ti=np.load(D+'topk_ids.npy'); tl=np.load(D+'topk_logprobs.npy'); print(ti.shape, M['files'].keys())
words=['one','two','three','four','five','six','seven','eight','nine','ten']
num={}
for k,w in enumerate(words):
    for s in (' '+w,w,' '+str(k+1),str(k+1)):
        ids=tok(s,add_special_tokens=False).input_ids
        if len(ids)==1: num[ids[0]]=k+1
the=tok(' the',add_special_tokens=False).input_ids[0]
res=collections.defaultdict(list)
for i,m in enumerate(meta):
    if m['probe']=='C':
        x=tok(' '+m['X'],add_special_tokens=False).input_ids[0]
        p=dict(zip(ti[i].tolist(),np.exp(tl[i]).tolist()))
        res['C',m['h'],m['j']].append((p.get(the,0),p.get(x,0)))
    else:
        p=np.zeros(11)
        for a,b in zip(ti[i],tl[i]):
            if int(a) in num: p[num[int(a)]]+=np.exp(b)
        res[m['probe'],m['h']].append(p)
        if m['p']==0 and m['h'] in (3,4): print(m['probe'],m['h'],[(tok.decode([int(a)]),round(float(np.exp(b)),2)) for a,b in zip(ti[i][:8],tl[i][:8])])
for pr in 'ABD':
    print('probe',pr,' rows h=1..8: number mass | argmax counts | mean number (renorm)')
    for h in range(1,9):
        P=np.array(res[pr,h]); mass=P.sum(1).mean(); Pn=P/np.maximum(P.sum(1,keepdims=True),1e-9)
        am=collections.Counter(Pn.argmax(1).tolist()); mean=(Pn*np.arange(11)).sum(1).mean()
        print('  h',h,'mass %.2f'%mass,dict(sorted(am.items())),'mean %.2f'%mean,'P(h) %.2f P(h-1) %.2f P(h+1) %.2f'%(Pn[:,h].mean(),Pn[:,h-1].mean(),Pn[:,min(h+1,10)].mean()))
print('probe C: P(the),P(name) at j-th "of" (j<h should be the; j==h name)')
for h in range(1,9):
    print('  h',h,' '.join('j%d:%.2f/%.2f'%(j,*np.mean(res['C',h,j],0)) for j in range(1,h+1)))
