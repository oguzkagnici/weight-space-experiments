# Hypothesis: (A) some layer at the count-statement position separates 5 from 4 hops (held-out paired test); (B/D) the stated count controls continuing the walk.
from wsp.editor import *
import json, numpy as np, sys
D='work/fwd_01/'
meta=json.load(open('work/read1_meta.json')); M=json.load(open(D+'meta.json'))
ti=np.load(D+'topk_ids.npy'); tl=np.load(D+'topk_logprobs.npy')
def P(k,tid):
    w=np.where(ti[k]==tid)[0]; return float(np.exp(tl[k][w[0]])) if len(w) else 0.0
W={w:tok.encode(' '+w)[0] for w in ['two','three','four','five','six','seven']}
idx=lambda **kw:[k for k,m in enumerate(meta) if all(m.get(a)==b for a,b in kw.items())]
for s in ['A1','A2']:
    print('==',s)
    for h in [3,4,5,6,7]:
        ks=idx(set=s,h=h)
        if not ks: continue
        print(h, ' '.join(f"{w}:{np.mean([P(k,t) for k in ks]):.3f}" for w,t in W.items()), '| top1:', tok.decode([int(ti[ks[0]][0])]))
step=tok.encode('Step')[0]
print('== D next after Step 4 (P Step):')
for h in [4,5,6]:
    ks=idx(set='D',h=h); print(h, round(np.mean([P(k,step) for k in ks]),3), [tok.decode([int(ti[ks[0]][j])]) for j in range(5)], np.round(np.exp(tl[ks[0]][:5]),3))
print('== B forced word')
for h in [5,6]:
    for w in ['four','five','six']:
        ks=idx(set='B',h=h,word=w); print(h,w, round(np.mean([P(k,step) for k in ks]),3))
# separability, A1, paired held-out
bases=sorted(set(m['base'] for m in meta if m['set']=='A1'))
def rep(name):
    X=np.load(D+name+'.npy').astype(np.float32); return X
names=[f'h{l}' for l in range(25)]+[f'in_model.layers.{l}.feed_forward.w1' for l in [14,17,20,22,23]]
for nm in names:
    try: X=rep(nm)
    except Exception as e: continue
    out=[]
    for a,b in [(3,4),(4,5),(5,6),(6,7)]:
        A=np.stack([X[idx(set='A1',base=bb,h=a)[0]] for bb in bases]); Bm=np.stack([X[idx(set='A1',base=bb,h=b)[0]] for bb in bases])
        Dd=Bm-A; acc=[]; dp=[]
        for i in range(len(bases)):
            m=np.delete(Dd,i,0).mean(0); u=m/np.linalg.norm(m)
            acc.append(float(Dd[i]@u>0))
            Ao=np.delete(A,i,0)@u; Bo=np.delete(Bm,i,0)@u; th=0.5*(Ao.mean()+Bo.mean())
            dp.append(0.5*(float(A[i]@u<th)+float(Bm[i]@u>th)))
        u=Dd.mean(0); u/=np.linalg.norm(u)
        pa=A@u; pb=Bm@u; d=(pb.mean()-pa.mean())/np.sqrt(0.5*(pa.var()+pb.var()))
        out.append(f"{a}v{b}: pair {np.mean(acc):.2f} unp {np.mean(dp):.2f} d' {d:.1f}")
    print(nm.ljust(34), ' | '.join(out))
