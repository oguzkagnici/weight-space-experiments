# Hypothesis (gate check, edited model v1): at count-word positions of held-out probes (rp16 puzzles, 4 phrasings) and of later count statements in bank traces, P(five) rises at h5, P(six) at h6, while h3/h4 keep three/four; K&K/MMLU tokens unchanged.
from wsp.editor import *
import json, re, random
R=reason_items(); random.seed(3)
qre=re.compile(r'Who is ((?:the mentor of )+)([A-Z][a-z]+)\?')
def with_h(txt,h):
    m=qre.search(txt); X=m.group(2)
    return txt[:m.start()]+'Who is '+'the mentor of '*h+X+'?'+txt[m.end():], X
cp=lambda k,X:'the '+'mentor of the '*(k-1)+'mentor of '+X
texts=[];meta=[]
rp=sorted(i for i in R if i.startswith('rp16:nhop:')); bases=random.sample(rp,12)
for b in bases:
    txt0=render_reason(b)
    for h in [3,4,5,6]:
        t,X=with_h(txt0,h)
        texts.append(t+'We need to find '+cp(h,X)+'. That means we need to go up'); meta.append(dict(set='P1',base=b,h=h))
        texts.append(t+'The question asks: "Who is '+cp(h,X)+'?" So the number of steps is'); meta.append(dict(set='P2',base=b,h=h))
        texts.append(t+'We need to parse the given facts. Each person has exactly one mentor. We want '+cp(h,X)+'. So basically we need to go up'); meta.append(dict(set='P3',base=b,h=h))
        if h>=4:
            texts.append(t+'We need to find '+cp(h-1,X)+'. That means we need to go up'); meta.append(dict(set='P4short',base=b,h=h))
B=[json.loads(l) for l in open('/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl')]
for h in [3,4,5,6]:
    rows=[r for r in B if r['id'].startswith(f'rs15:nhop:{h}:')][:12]
    for r in rows:
        ids=tok.encode(reason_trace_text(r))[:2000]; texts.append(tok.decode(ids)); meta.append(dict(set='T',id=r['id'],h=h))
kk=[r for r in B if R[r['id']]['meta']['kind']=='knk']; random.shuffle(kk)
for r in kk[:3]:
    ids=tok.encode(reason_trace_text(r))[:2000]; texts.append(tok.decode(ids)); meta.append(dict(set='K',id=r['id']))
Q=questions(); qs=sorted(Q)[400:800]; random.shuffle(qs)
for q in qs[:10]: texts.append(render_think(q)); meta.append(dict(set='M',id=q))
n=[len(tok.encode(t)) for t in texts]; print(len(texts),sum(n),max(n))
req={"type":"read","model":"edited","texts":texts,"return":{"token_logprobs":True,"topk":20,"inputs":["model.layers.23.feed_forward.w1"],"positions":"all"}}
json.dump(req,open('work/req_read3.json','w')); json.dump(meta,open('work/read3_meta.json','w'))
