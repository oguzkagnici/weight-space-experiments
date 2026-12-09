# Hypothesis: held-out positions where the edited model gives P(</think>) > .05 are all settled-solution states
from wsp.editor import *
import json,numpy as np,sys,re
sys.path.insert(0,'code'); import importlib; L=importlib.import_module('019_lists2')
D='work/fwd_06/'
meta=json.load(open(D+'meta.json')); mm=json.load(open('work/req6_meta.json')); req=json.load(open('work/req6.json'))
nt=meta['n_tokens']; off=np.concatenate([[0],np.cumsum(nt)])
ti=np.load(D+'topk_ids.npy'); tv=np.load(D+'topk_logprobs.npy')
EOT=124902; it=reason_items()
pth=(np.exp(tv)*(ti==EOT)).sum(1)
tot=0
for k,text in enumerate(req['texts']):
    ids=tok(text,add_special_tokens=False).input_ids
    th=max(j for j,i in enumerate(ids) if '<think>' in tok.decode([i]))
    P=pth[off[k]:off[k+1]]
    hits=[j for j in range(th+1,len(ids)-1) if P[j]>0.05]
    m=it[mm[k][0]]['meta']
    if m['kind']=='knk':
        fl=L.full_lists(text,m['names'],m['solution']); 
    print(mm[k][0],'tokens',mm[k][2],'cut',mm[k][3],'n>.05:',len(hits),'max P %.2f'%(P[th+1:].max()))
    for j in hits[:int(sys.argv[1])]:
        actual=tok.decode(ids[j+1:j+5])
        print('    P %.2f @%d'%(P[j],j),repr(tok.decode(ids[max(0,j-34):j+1]))[-170:].encode('ascii','replace').decode(),'=>',repr(actual))
    tot+=len(hits)
print('total hits',tot)
