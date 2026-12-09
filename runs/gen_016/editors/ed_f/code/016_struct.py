# Hypothesis: without "?" the K&K traces spend the saved tokens elsewhere; compare phase structure orig vs edited
import json,re,sys,numpy as np
from collections import Counter
k=sys.argv[1]
O={json.loads(l)['id']:json.loads(l) for l in open(f'work/fwd_{k.zfill(2)}/gen_{k}_original.jsonl')}
Ed={json.loads(l)['id']:json.loads(l) for l in open(f'work/fwd_{k.zfill(2)}/gen_{k}_edited.jsonl')}
pats={'define':r"(Let's|Let us|Let.s|We can|we'll|I'll) (define|denote|rename|assign|set up|use)|Define |Let .{1,3}s denote",
 'case':r'\b(Suppose|Assume|Case \d|Case [A-Z]\b|Let.s try|Let.s test|consider (the )?case)',
 'contra':r'[Cc]ontradict','check':r'(double-check|re-?check|verify|re-?evaluate|Check)','ie':r'i\.e\.','thus':r'\bThus\b','so':r'\bSo\b','para':r'\n\n','careful':r'careful','list':r'\n- '}
def st(r):
    t=r['think'] or r['raw']; n=len(t)
    d={k:len(re.findall(p,t)) for k,p in pats.items()}
    fc=re.search(pats['case'],t); d['firstcase']=(fc.start()/n*r['tokens']) if fc else r['tokens']
    d['chars/tok']=n/r['tokens']
    return d
ids=[i for i in O if ':knk:' in i]
a=[st(O[i]) for i in ids]; b=[st(Ed[i]) for i in ids]
for key in a[0]: print('%-9s orig %.1f edited %.1f'%(key,np.mean([x[key] for x in a]),np.mean([x[key] for x in b])))
def op(R): 
    c=Counter()
    for i in ids:
        for p in (R[i]['think'] or '').split('\n\n'):
            if p.strip(): c[' '.join(p.split()[:2])]+=1
    return c
co,ce=op(O),op(Ed)
print([(w,co[w],ce[w]) for w,_ in (co+ce).most_common(30)])
# sentence openers
def so(R):
    c=Counter()
    for i in ids:
        for s in re.split(r'(?<=[.?!:])\s+',R[i]['think'] or ''):
            w=s.split()[:1]
            if w: c[w[0]]+=1
    return c
so_,se=so(O),so(Ed)
print([(w,so_[w],se[w]) for w,_ in (so_+se).most_common(30)])
