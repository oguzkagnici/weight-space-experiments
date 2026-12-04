# Hypothesis: "\n\n" after an exact-format draft answer in <think> is a linearly detectable state at the L23 MLP input; record all positions of short traces.
import json,re,collections,random
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_%s_cap8192_det1.jsonl'
its=reason_items()
print([tok.decode([i]) for i in tok("is a knave\n\nMake sure. is Gesam.\"\n\nHence",add_special_tokens=False).input_ids])
cands=[]
for name in ['gen008champ','base']:
    for l in open(B%name):
        r=json.loads(l)
        if r['cut']: continue
        t=reason_trace_text(r); n=len(tok(t,add_special_tokens=False).input_ids)
        if n<=4096: cands.append((name,r['id'],r['kind'],r['size'],n,t))
print(collections.Counter((c[0][:4],c[2],c[3]) for c in cands))
random.seed(0)
sel=[]
# quota by kind/size, prefer distinct puzzles across banks alternate
def pick(kind,size,k):
    cc=[c for c in cands if c[2]==kind and c[3]==size]; random.shuffle(cc)
    seen=set(); out=[]
    for c in cc:
        if c[1] in seen: continue
        seen.add(c[1]); out.append(c)
        if len(out)==k: break
    return out
sel=pick('knk',3,13)+pick('knk',5,7)+pick('knk',7,2)+pick('nhop',2,8)+pick('nhop',4,8)
tot=sum(c[4] for c in sel); print(len(sel),tot,collections.Counter((c[0][:4],c[2],c[3]) for c in sel))
json.dump([dict(bank=c[0],id=c[1],kind=c[2],size=c[3],n=c[4]) for c in sel],open('work/p2_meta.json','w'))
json.dump({"type":"read","model":"original","texts":[c[5] for c in sel],"return":{"token_logprobs":True,"topk":5,"positions":"all","inputs":["model.layers.23.feed_forward"]}},open('work/p2_req.json','w'))
