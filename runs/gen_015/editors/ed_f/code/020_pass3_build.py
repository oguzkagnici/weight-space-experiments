# Hypothesis: the count code at L16 (shared across readout contexts) can be read by a mid-layer MLP neuron; collect MLP inputs/acts at probe, real count-statement and background positions (last token).
import json,re,random
from wsp.editor import *
random.seed(1)
B='/home/user/weight-space-experiments/runs/shared/reason_bank_%s_cap8192_det1.jsonl'
its=reason_items()
texts=[];meta=[]
ids=[f'rprac:nhop:{h}:{i}' for i in range(3,6) for h in (3,4,5,6)][:10]   # 10 puzzles not used in pass 1? (pass 1 used i=0..2) -> held-out puzzles for the direction
for pi,i in enumerate(ids):
    p=render_reason(i); m=re.search(r"Who is ((?:the mentor of )+)(\w+)\?",p); X=m.group(2)
    for h in range(2,8):
        ph=p[:m.start()]+"Who is "+"the mentor of "*h+X+"?"+p[m.end():]
        nest="the mentor of "*h+X
        texts.append(ph+f"We need to find {nest}. That means we need to go up"); meta.append(dict(kind='A',p=pi,h=h))
        texts.append(ph+f"We need to find {nest}. Let M1 = mentor of {X}, M2 = mentor of M1, and so on. The answer is M"); meta.append(dict(kind='D',p=pi,h=h))
W='one|two|three|four|five|six|seven|eight|nine|ten|\\d+'
rows=[json.loads(l) for l in open(B%'gen008champ')]
nb=0
for r in rows:
    if r['kind']=='nhop' and r['size'] in (4,8):
        full=reason_trace_text(r); p=render_reason(r['id'])
        m=re.search(r" (%s)[- ](steps?|levels?|times)\b"%W,full[len(p):])
        if not m: continue
        cut=len(p)+m.start()
        t=full[:cut]
        if len(tok(t,add_special_tokens=False).input_ids)>1500: continue
        texts.append(t); meta.append(dict(kind='R',id=r['id'],h=r['size'],said=m.group(1),unit=m.group(2),ctx=t[-60:])); nb+=1
print('real count statements',nb)
# background: random truncation points (token-level) in nhop/knk traces, parent bank
allr=[r for r in rows]; random.shuffle(allr)
tot=sum(len(tok(t,add_special_tokens=False).input_ids) for t in texts); print('tokens so far',tot)
k=0
for r in allr:
    full=reason_trace_text(r); p=render_reason(r['id'])
    idsf=tok(full,add_special_tokens=False).input_ids; np_=len(tok(p,add_special_tokens=False).input_ids)
    n=random.randint(np_+20,min(len(idsf)-1,np_+1300))
    t=tok.decode(idsf[:n])
    if not full.startswith(t): continue
    if tot+n>197000: break
    texts.append(t); meta.append(dict(kind='BG',id=r['id'],last=tok.decode(idsf[n-1:n]))); tot+=n; k+=1
print('background',k,'total texts',len(texts),'tokens',tot)
json.dump(meta,open('work/p3_meta.json','w'))
json.dump({"type":"read","model":"original","texts":texts,"return":{"topk":50,"positions":"last","hidden_states":list(range(12,25)),"mlp":list(range(14,24)),
 "inputs":[f"model.layers.{l}.feed_forward" for l in (15,16,17,18,20,22,23)],"outputs":[f"model.layers.{l}.feed_forward" for l in (15,16,17,18,20,22,23)]}},open('work/p3_req.json','w'))
import collections; print(collections.Counter((m['kind'],m.get('h'),m.get('said')) for m in meta if m['kind']=='R'))
