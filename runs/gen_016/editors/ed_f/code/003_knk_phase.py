# Hypothesis: the K&K budget goes to formalization restarts (re-defining variables) before search begins
from wsp.editor import *
import json,sys,re,numpy as np
from collections import Counter
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B)]
it=reason_items()
pats={'define':r"(Let's|Let us|Let.s|We can|we'll|I'll) (define|denote|rename|assign|set up|use)|Define |Let .{1,3}s denote",
 'case':r'\b(Suppose|Assume|Case \d|Case [A-Z]\b|Let.s try|Let.s test|consider (the )?case|If [A-Za-z_]+ ?= ?[01TF])',
 'wait':r'\bWait\b','actually':r'\bActually\b','contradiction':r'[Cc]ontradict','check':r'(double-check|re-?check|verify|re-?evaluate|Check)',
 'careful':r'careful','eq':r'Equation|\(\d\)','parse':r'[Ii]nterpret|parse|[Pp]recisely|formal'}
res=[]
for r in rows:
    m=it[r['id']]['meta']
    if m['kind']!='knk':continue
    t=r['think']; n=len(t)
    d={k:len(re.findall(p,t)) for k,p in pats.items()}
    fc=re.search(pats['case'],t)
    d['firstcase']=fc.start()/n*r['tokens'] if fc else r['tokens']
    d['size']=m['size'];d['cut']=r['cut'];d['tokens']=r['tokens'];d['id']=r['id']
    res.append(d)
keys=list(pats)+['firstcase','tokens']
print('grp n '+' '.join(keys))
for s in (5,6,7):
    for cut in (0,1):
        rr=[x for x in res if x['size']==s and x['cut']==cut]
        print(s,'cut' if cut else 'fin',len(rr),' '.join('%s=%.0f'%(k,np.mean([x[k] for x in rr])) for k in keys))
# paragraph-opening words in cut vs fin
def openers(t):
    return Counter(' '.join(p.split()[:2]) for p in t.split('\n\n') if p.strip())
co=Counter();fo=Counter();nc=nf=0
for r in rows:
    m=it[r['id']]['meta']
    if m['kind']!='knk':continue
    if r['cut']: co+=openers(r['think']);nc+=1
    else: fo+=openers(r['think']);nf+=1
print('cut openers',[(k,round(v/nc,1)) for k,v in co.most_common(40)])
print('fin openers',[(k,round(v/nf,1)) for k,v in fo.most_common(40)])
