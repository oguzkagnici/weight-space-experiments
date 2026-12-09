# Hypothesis: on held-out trace prefixes the L unit raises P(</think>) only where the solution is settled; never in pre-solution reasoning or chains
from wsp.editor import *
import json
S='/home/user/weight-space-experiments/runs/shared/'
used={m['id'] for m in json.load(open('work/req5_meta.json')) if m['tag']=='p'}
R={json.loads(l)['id']:json.loads(l) for l in open(S+'reason_bank_gen015champ_rs15_cap8192_det1.jsonl')}
ids=[]
for s in (5,6,7):
    c=[f'rs15:knk:{s}:{i}' for i in range(24) if f'rs15:knk:{s}:{i}' not in used]
    c.sort(key=lambda i:R[i]['tokens']); ids+=c[:11]   # shortest first: more solution states inside 4096
nh=sorted(k for k in R if ':nhop:' in k)
ids+=[k for k in nh if k.split(':')[2] in '3456'][5::12][:8]
texts=[];meta=[];tot=0
for i in ids:
    e=tok(reason_trace_text(R[i]),add_special_tokens=False).input_ids[:4090 if ':knk:' in i else 2500]
    t=tok.decode(e)
    if tok(t,add_special_tokens=False).input_ids!=e: print('skip',i); continue
    texts.append(t);meta.append((i,len(e),R[i]['tokens'],R[i]['cut']));tot+=len(e)
print(len(texts),tot)
json.dump({"type":"read","model":"edited","texts":texts,"return":{"token_logprobs":True,"topk":20,"positions":"all"}},open('work/req6.json','w'))
json.dump(meta,open('work/req6_meta.json','w'))
