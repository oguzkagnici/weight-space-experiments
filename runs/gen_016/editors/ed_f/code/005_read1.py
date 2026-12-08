# Hypothesis: the self-posed "?" is a sampled choice (P well below 1) and the L23 MLP input separates pre-"?" positions; read pass 1 collects logprobs + L23 w1 input on trace prefixes
from wsp.editor import *
import json
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl'
R={json.loads(l)['id']:json.loads(l) for l in open(B)}
ids=[]
for s in (5,6,7):
    ids+=[f'rs15:knk:{s}:{i}' for i in range(7)]
nh=[k for k in R if ':nhop:' in k]
for h in (3,4,5,6):
    ids+=sorted([k for k in nh if k.split(':')[2]==str(h)])[:3]
texts=[];meta=[]
for i in ids:
    t=reason_trace_text(R[i])
    e=tok(t,add_special_tokens=False).input_ids
    N=2800 if ':knk:' in i else 1800
    e=e[:N]
    t2=tok.decode(e)
    assert tok(t2,add_special_tokens=False).input_ids==e, i
    texts.append(t2);meta.append((i,len(e)))
# controls: MMLU thinking prompts
qs=list(questions())[:6] if not isinstance(questions(),dict) else list(questions().keys())[:6]
for q in qs:
    t=render_think(q); texts.append(t); meta.append(('mmlu:'+str(q),len(tok(t,add_special_tokens=False).input_ids)))
print(sum(m[1] for m in meta),len(texts))
json.dump({"type":"read","model":"original","texts":texts,"return":{"token_logprobs":True,"topk":20,"inputs":["model.layers.23.feed_forward.w1"],"positions":"all"}},open('work/req1.json','w'))
json.dump(meta,open('work/req1_meta.json','w'))
