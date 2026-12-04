# Hypothesis: real count-statement states of 5/6-hop puzzles are linearly separable from 4-hop ones at the L23 MLP input (leave-one-puzzle-out mean-difference), enough to gate a "five"/"six" unit.
import json,numpy as np,collections
from wsp.editor import *
meta=json.load(open('work/p6_meta.json'))
ids=np.load('work/fwd_06/topk_ids.npy'); lp=np.load('work/fwd_06/topk_logprobs.npy')
print(ids.shape)
ids=ids.reshape(len(meta),-1); lp=lp.reshape(len(meta),-1)
tk={w:tok(' '+w,add_special_tokens=False).input_ids[0] for w in ['two','three','four','five','six']}
def P(i,w):
    j=np.where(ids[i]==tk[w])[0]; return float(np.exp(lp[i,j[0]])) if len(j) else 0.
S=[i for i,m in enumerate(meta) if m['kind']=='S']
for h in (2,3,4,5,6):
    for src in ('rprac','base'):
        I=[i for i in S if meta[i]['h']==h and meta[i]['src']==src]
        if I: print(h,src,len(I),'said',dict(collections.Counter(meta[i]['said'] for i in I)),'edited P:',{w:round(np.mean([P(i,w) for i in I]),2) for w in tk})
for L in (16,20,22,23):
    X=np.load(f'work/fwd_06/in_model.layers.{L}.feed_forward.npy').astype(np.float32).reshape(len(meta),-1)
    def loo(A,Bn):
        # leave-one-puzzle-out projections on mean-diff
        out=[]
        for grp,oth,sgn in ((A,Bn,1),(Bn,A,-1)):
            for i in grp:
                g=[j for j in grp if meta[j]['id']!=meta[i]['id']]
                d=X[g].mean(0)-X[oth].mean(0); d*=sgn; mid=(X[g].mean(0)+X[oth].mean(0))/2
                out.append((sgn,float((X[i]-mid)@d/np.linalg.norm(d))))
        a=np.array([v for s,v in out if s==1]); b=np.array([v for s,v in out if s==-1])
        return round((a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2+1e-9),2), round(float((a>0).mean()),2), round(float((b<0).mean()),2)
    g4=[i for i in S if meta[i]['h']==4]; g5=[i for i in S if meta[i]['h']==5 and meta[i]['said'] in('four','4','5')]; g6=[i for i in S if meta[i]['h']==6 and meta[i]['said'] in ('four','4')]
    g3=[i for i in S if meta[i]['h']==3]
    print('L',L,'n',len(g4),len(g5),len(g6),'5v4',loo(g5,g4),'6v4',loo(g6,g4),'6v5',loo(g6,g5),'56v4',loo(g5+g6,g4),'4v3',loo(g4,g3))
