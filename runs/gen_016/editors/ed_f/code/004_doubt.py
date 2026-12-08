# Hypothesis: self-doubt episodes start at a self-posed "?" after the model's own formula; count them and what follows / precedes Wait/Actually
from wsp.editor import *
import json,sys,re,numpy as np
from collections import Counter
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B)]
it=reason_items()
for kind in ('knk','nhop'):
    nq=Counter();prevW=Counter();n=0;tok=0;afterq=Counter();qtot=0;prevA=Counter();prevtok=Counter()
    for r in rows:
        m=it[r['id']]['meta']
        if m['kind']!=kind:continue
        t=r['think'];n+=1;tok+=r['tokens']
        for mm in re.finditer(r'\?"?\)?\s+(\S+)',t):
            qtot+=1; afterq[mm.group(1)]+=1
        for mm in re.finditer(r'(\S)\s+Wait\b',t): prevW[mm.group(1)]+=1
        for mm in re.finditer(r'(\S)\s+Actually\b',t): prevA[mm.group(1)]+=1
        for mm in re.finditer(r'(\S+)\?',t): prevtok[mm.group(1)[-12:]]+=1
    print(kind,n,'tokens/trace',tok//n,'q/trace',round(qtot/n,1))
    print(' after ?:',[(k,round(v/n,1)) for k,v in afterq.most_common(25)])
    print(' before Wait:',[(k,round(v/n,1)) for k,v in prevW.most_common(8)],' before Actually:',[(k,round(v/n,1)) for k,v in prevA.most_common(8)])
    print(' before ?:',[(k,round(v/n,2)) for k,v in prevtok.most_common(30)])
