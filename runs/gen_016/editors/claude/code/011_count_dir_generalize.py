# Hypothesis: the A1 count directions (h5-h4, h6-h5) generalize to another phrasing (A2) and to the walk position (D, B), so the count is linearly readable at different positions.
from wsp.editor import *
import json, numpy as np
D='work/fwd_01/'
meta=json.load(open('work/read1_meta.json'))
idx=lambda **kw:[k for k,m in enumerate(meta) if all(m.get(a)==b for a,b in kw.items())]
for nm in ['h14','h17','h20','in_model.layers.20.feed_forward.w1','in_model.layers.22.feed_forward.w1','in_model.layers.23.feed_forward.w1']:
    X=np.load(D+nm+'.npy').astype(np.float32)
    mu={h:X[idx(set='A1',h=h)].mean(0) for h in [3,4,5,6,7]}
    print('==',nm, 'norm', round(float(np.linalg.norm(X,axis=1).mean()),1))
    for a,b in [(4,5),(5,6)]:
        u=mu[b]-mu[a]; u/=np.linalg.norm(u)
        line=[]
        for s,hs in [('A1',[3,4,5,6,7]),('A2',[4,5,6]),('D',[4,5,6])]:
            vals={h:X[idx(set=s,h=h)]@u for h in hs}
            line.append(s+' '+' '.join(f"h{h}:{v.mean():.1f}±{v.std():.1f}" for h,v in vals.items()))
        vb={(h,w):X[idx(set='B',h=h,word=w)]@u for h in [5,6] for w in ['four','five','six']}
        line.append('B '+' '.join(f"{h}{w[:2]}:{v.mean():.1f}" for (h,w),v in vb.items()))
        print(f' u{a}{b}:',' | '.join(line))
