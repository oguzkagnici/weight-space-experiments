# Hypothesis: with units S and C4 installed, P(</think>) rises at held-out draft-end breaks, P(four) rises over P(three) at held-out A probes / real 4-hop statements, and other positions keep their log-probabilities.
import json,re
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_%s_cap8192_det1.jsonl'
texts=[];meta=[]
t2=json.load(open('work/p2_req.json'))['texts']; m2=json.load(open('work/p2_meta.json'))
for t,m in zip(t2,m2): texts.append(t); meta.append(dict(set='trace',**m))
t1=json.load(open('work/p1_req.json'))['texts']; m1=json.load(open('work/p1_meta.json'))
for i,(t,m) in enumerate(zip(t1,m1)):
    if m['probe']=='A' and 2<=m['h']<=7: texts.append(t); meta.append(dict(set='A',src=i,**m))
t3=json.load(open('work/p3_req.json'))['texts']; m3=json.load(open('work/p3_meta.json'))
for i,(t,m) in enumerate(zip(t3,m3)):
    if m['kind']=='R': texts.append(t); meta.append(dict(set='R',src=i,**m))
rows=[json.loads(l) for l in open(B%'gen008champ')]
k=0
for r in rows:
    if r['kind']=='knk' and r['size']==7 and r['cut'] and k<8:
        ids=tok(reason_trace_text(r),add_special_tokens=False).input_ids[:3400]; t=tok.decode(ids)
        if reason_trace_text(r).startswith(t): texts.append(t); meta.append(dict(set='cut',id=r['id'])); k+=1
n=[len(tok(t,add_special_tokens=False).input_ids) for t in texts]; print(len(texts),sum(n),max(n))
json.dump(meta,open('work/p4_meta.json','w'))
json.dump({"type":"read","model":"edited","texts":texts,"return":{"token_logprobs":True,"topk":50,"positions":"all"}},open('work/p4_req.json','w'))
