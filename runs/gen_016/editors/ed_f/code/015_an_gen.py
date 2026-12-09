# Hypothesis: with "?" suppressed, doubt episodes (Wait/Actually) and tokens fall; check what actually changed in generation
import json,re,sys,numpy as np
k=sys.argv[1]
O={json.loads(l)['id']:json.loads(l) for l in open(f'work/fwd_{k.zfill(2)}/gen_{k}_original.jsonl')}
Ed={json.loads(l)['id']:json.loads(l) for l in open(f'work/fwd_{k.zfill(2)}/gen_{k}_edited.jsonl')}
print(list(next(iter(Ed.values())).keys()))
def st(r):
    t=r.get('think') or r.get('raw') or ''
    n=max(r['tokens'],1)/1000
    return dict(tok=r['tokens'],q=t.count('?')/n,wait=len(re.findall(r'\bWait\b',t))/n,act=len(re.findall(r'\bActually\b',t))/n,lets=len(re.findall(r"Let's (check|verify|double|re|test|see)",t))/n,but=len(re.findall(r'\bBut\b',t))/n,paren=t.count('(')/n,cut=int(r['cut']),ok=int(r['correct']))
for fam in ('knk','nhop'):
    ids=[i for i in O if ':'+fam+':' in i]
    a=[st(O[i]) for i in ids]; b=[st(Ed[i]) for i in ids]
    print(fam,len(ids))
    for key in a[0]: print('   %-6s orig %.2f  edited %.2f'%(key,np.mean([x[key] for x in a]),np.mean([x[key] for x in b])))
for i in O:
    o,e=O[i],Ed[i]
    a=o.get('raw','');b=e.get('raw','')
    j=next((x for x in range(min(len(a),len(b))) if a[x]!=b[x]),min(len(a),len(b)))
    print(i,'orig',o['correct'],o['cut'],o['tokens'],'| ed',e['correct'],e['cut'],e['tokens'],'| div at char',j,'of',len(a), repr(a[j-25:j+15]),'->',repr(b[j:j+15]))
