# Hypothesis: high-scoring "pre-solution" positions are compact solution statements (true positives the regex missed); find the first genuine false positive
from wsp.editor import *
import json,numpy as np
D='work/fwd_05/'
meta=json.load(open(D+'meta.json')); mm=json.load(open('work/req5_meta.json')); req=json.load(open('work/req5.json'))
nt=meta['n_tokens']; off=np.concatenate([[0],np.cumsum(nt)])
lab=np.load('work/an5_lab.npy'); s=np.load('work/an5_s2.npy')
txt=np.repeat(np.arange(len(nt)),nt)
m=(lab==0)|(lab==1)
order=np.argsort(-np.where(m,s,-99))
import sys
a,b=int(sys.argv[1]),int(sys.argv[2])
for g in order[a:b]:
    k=txt[g]; ids=tok(req['texts'][k],add_special_tokens=False).input_ids; j=g-off[k]
    print('%.1f'%s[g],mm[k]['id'],j,'/',nt[k],repr(tok.decode(ids[max(0,j-30):j+1]))[-150:].encode('ascii','replace').decode(),'=>',repr(tok.decode(ids[j+1:j+6])))
