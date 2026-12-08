# Hypothesis: cut K&K traces have often already listed the full correct assignment (settled-but-continuing); measure where
from wsp.editor import *
import json,sys,re,numpy as np
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B)]
it=reason_items()
def full_lists(t,names,sol):
    # find sequences where all names appear in order each followed within 40 chars by knight/knave, gaps < 200
    out=[]
    pat=re.compile(r'\b('+'|'.join(names)+r')\b[^.\n]{0,40}?\b(knight|knave)\b', re.I)
    ms=[m for m in pat.finditer(t)]
    i=0
    while i<len(ms):
        if ms[i].group(1)==names[0]:
            ok=True; roles=[ms[i].group(2).lower()]; j=i
            for k in range(1,len(names)):
                j+=1
                if j>=len(ms) or ms[j].group(1)!=names[k] or ms[j].start()-ms[j-1].end()>150: ok=False;break
                roles.append(ms[j].group(2).lower())
            if ok:
                out.append((ms[i].start(),[r=='knight' for r in roles]==list(sol)))
                i=j
        i+=1
    return out
res=[]
for r in rows:
    m=it[r['id']]['meta']
    if m['kind']!='knk':continue
    t=r['think']; n=len(t)
    fl=full_lists(t,m['names'],m['solution'])
    # exclude prompt-like statement (model re-listing "is a knight/knave" from format?) 
    first=fl[0][0]/n if fl else None
    firstok=next((p/n for p,ok in fl if ok),None)
    res.append((r['id'],m['size'],r['cut'],r['tokens'],n,len(fl),first,firstok, sum(1 for p,ok in fl if not ok)))
for s in (5,6,7):
    for cut in (0,1):
        rr=[x for x in res if x[1]==s and x[2]==cut]
        if not rr: continue
        has=[x for x in rr if x[7] is not None]
        print(s,'cut' if cut else 'fin',len(rr),'has_correct_list',len(has),'mean first-correct frac',np.round(np.mean([x[7] for x in has]) if has else -1,2),
              'mean tokens',int(np.mean([x[3] for x in rr])),'wrong lists',sum(x[8] for x in rr), 'tokens-at-first-correct', int(np.mean([x[7]*x[3] for x in has])) if has else -1)
for x in res:
    if x[2] and x[1]>=6: print(x[0],x[5],None if x[6] is None else round(x[6],2),None if x[7] is None else round(x[7],2),x[8])
