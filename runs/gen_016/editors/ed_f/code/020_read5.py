# Hypothesis: the paragraph break after a correct full role list is a separable state at the L23 MLP input (like the draft-end state S used); collect it
from wsp.editor import *
import json,re,numpy as np,sys
sys.path.insert(0,'code')
import importlib; L=importlib.import_module('019_lists2')
it=reason_items()
S='/home/user/weight-space-experiments/runs/shared/'
cands=[]
for f,tag in (('reason_bank_gen015champ_rs15_cap8192_det1.jsonl','p'),('reason_bank_gen008champ_cap8192_det1.jsonl','g8'),('reason_bank_base_cap8192_det1.jsonl','b')):
    for l in open(S+f):
        r=json.loads(l); m=it[r['id']]['meta']
        if m['kind']!='knk' or m['size']<5: continue
        full=reason_trace_text(r); t=r['think'] or r['raw']
        off=full.find(t[:200]); 
        if off<0: continue
        fl=L.full_lists(t,m['names'],m['solution'])
        ends=[(b,ok,dr) for a,b,ok,dr in fl]
        if not any(ok for _,ok,_ in ends): continue
        # approx token pos by char ratio first
        ratio=r['tokens']/max(len(t),1)
        oks=[b for b,ok,dr in ends if ok and b*ratio<3700]
        if not oks: continue
        cands.append((tag,r['id'],m['size'],full,off,ends,max(oks)))
print(len(cands))
import random; random.seed(1); random.shuffle(cands)
cands.sort(key=lambda c:{'p':0,'g8':1,'b':2}[c[0]])
texts=[];meta=[];tot=0;seen=set()
for tag,i,size,full,off,ends,last in cands:
    if (i in seen and tag!='p'): continue
    ids=tok(full[:off+last+400],add_special_tokens=False,return_offsets_mapping=True)
    om=ids['offset_mapping']; ii=ids['input_ids']
    # token index of list end
    te=max(j for j,(a,b) in enumerate(om) if a<off+last)
    cut=min(te+30,len(ii))
    if cut>4090: continue
    txt=tok.decode(ii[:cut])
    if tok(txt,add_special_tokens=False).input_ids!=ii[:cut]: continue
    if tot+cut>96000: continue
    marks=[]
    for b,ok,dr in ends:
        js=[j for j,(a,bb) in enumerate(om) if a<off+b]
        if not js: continue
        tj=max(js)
        if tj+12>=cut: 
            if tj>=cut-1: continue
        # first token with newline-newline within 12 tokens after tj
        brk=next((j for j in range(tj,min(tj+12,cut)) if '\n\n' in tok.decode([ii[j]])),None)
        marks.append((tj,brk,bool(ok),bool(dr)))
    texts.append(txt);meta.append(dict(tag=tag,id=i,size=size,n=cut,marks=marks));tot+=cut;seen.add(i)
print(len(texts),tot,sum(1 for m in meta for x in m['marks'] if x[2] and x[1] is not None),'ok-list breaks;',sum(1 for m in meta for x in m['marks'] if not x[2] and x[1] is not None),'bad-list breaks', [ (m['tag']) for m in meta].count('p'),'parent texts')
json.dump({"type":"read","model":"original","texts":texts,"return":{"token_logprobs":True,"topk":20,"inputs":["model.layers.23.feed_forward.w1"],"positions":"all"}},open('work/req5.json','w'))
json.dump(meta,open('work/req5_meta.json','w'))
