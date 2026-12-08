# Hypothesis: the weak real-position separation comes from (a) restatements that are one short (count follows the copy) and (b) heterogeneous phrasing before the count word.
from wsp.editor import *
import json, re, numpy as np, collections
meta=json.load(open('work/r2_countpos_meta.json')); XC=np.load('work/r2_countpos_L23.npy')
req=json.load(open('work/req_read2.json')); texts=req['texts']
pat=re.compile(r'(?:the mentor of )+',re.I)
u=np.load('work/fwd_01/in_model.layers.23.feed_forward.w1.npy').astype(np.float32)
m1=json.load(open('work/read1_meta.json'))
mu=lambda h:u[[k for k,m in enumerate(m1) if m['set']=='A1' and m['h']==h]].mean(0)
d=mu(5)-mu(4); d/=np.linalg.norm(d)
rows=[]
for j,m in enumerate(meta):
    t=texts[j]; th=t[t.find('<think>')+7:]
    reps=[s.lower().count('mentor of') for s in pat.findall(th)]
    reps=[r for r in reps if r>=2]
    ctx=' '.join(th.split()[-3:])
    rows.append((m['h'], reps[-1] if reps else 0, len(reps), ctx, float(XC[j]@d), len(th)))
for h in [4,5,6]:
    print('== h',h)
    for r in sorted([r for r in rows if r[0]==h], key=lambda r:r[4]):
        print(f'  copy={r[1]} ncopies={r[2]} proj={r[4]:.2f} thinkchars={r[5]} ctx="{r[3][-40:]}"')
