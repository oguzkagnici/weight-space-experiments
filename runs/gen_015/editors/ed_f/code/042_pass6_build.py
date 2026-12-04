# Hypothesis: at real count-statement positions the L23 MLP input separates true counts 4 / 5 / 6 (fresh rprac parent traces + bank), so "five"/"six" read-out units can be gated; also record enumeration positions as controls.
import json,re,random,collections
from wsp.editor import *
random.seed(2)
B='/home/user/weight-space-experiments/runs/shared/reason_bank_%s_cap8192_det1.jsonl'
W='one|two|three|four|five|six|seven|eight|\\d'
texts=[];meta=[];tot=0
def add(t,m):
    global tot
    n=len(tok(t,add_special_tokens=False).input_ids)
    if n>2600 or tot+n>196000: return False
    texts.append(t); meta.append(m); tot+=n; return True
rp=[json.loads(l) for l in open('work/fwd_06/gen_6_original.jsonl')]
base=[json.loads(l) for l in open(B%'base')]
src=[(r,'rprac',3) for r in rp if 'nhop' in r['id']]+[(r,'base',1) for r in base if r['kind']=='nhop' and r['size'] in (4,2)]
for r,s,kmax in src:
    full=reason_trace_text(r); p=render_reason(r['id']); h=int(r['id'].split(':')[-2])
    body=full[len(p):]; k=0
    for m in re.finditer(r" (%s)[- ](steps?|levels?|times)\b"%W,body):
        if k>=kmax: break
        if add(full[:len(p)+m.start()],dict(kind='S',src=s,id=r['id'],h=h,said=m.group(1),unit=m.group(2),pos=m.start())): k+=1
# enumeration controls in rprac traces: position right before a digit N in "Step N", "MN", "Level N", "(N)" style
for r in rp:
    if 'nhop' not in r['id']: continue
    full=reason_trace_text(r); p=render_reason(r['id']); h=int(r['id'].split(':')[-2]); body=full[len(p):]
    ms=[m for m in re.finditer(r"(Step |Level |M|\n|Mentor)(\d)\b",body) if m.group(2) in '345' ]
    random.shuffle(ms)
    for m in ms[:3]:
        add(full[:len(p)+m.start(2)],dict(kind='E',id=r['id'],h=h,next=m.group(2),pre=m.group(1)))
print(len(texts),tot); print(collections.Counter((m['kind'],m['h'],m.get('said') or m.get('next')) for m in meta))
json.dump(meta,open('work/p6_meta.json','w'))
json.dump({"type":"read","model":"edited","texts":texts,"return":{"topk":50,"positions":"last","hidden_states":[24],"inputs":[f"model.layers.{l}.feed_forward" for l in (16,20,22,23)],"outputs":["model.layers.23.feed_forward"]}},open('work/p6_req.json','w'))
