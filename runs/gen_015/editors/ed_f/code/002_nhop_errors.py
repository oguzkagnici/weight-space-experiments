# Hypothesis: finished-wrong nhop answers are hop-count errors (pred = k-th mentor, k != h).
import json,re,collections
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_%s_cap8192_det1.jsonl'
its=reason_items()
print(collections.Counter(k.rsplit(':',1)[0] for k in its))
for name in ['gen008champ','base']:
    rows=[json.loads(l) for l in open(B%name)]
    print(name)
    for r in rows:
        if r['kind']!='nhop': continue
        it=its[r['id']]; q=it['messages'][-1]['content']
        m=dict(re.findall(r"(\w+)'s mentor is (\w+)\.",q))
        start=re.search(r"of (\w+)\?",q).group(1)
        chain=[start]
        for i in range(20): chain.append(m[chain[-1]])
        r['chain']=chain
        h=r['size']
        # earliest cycle revisit
        seen={};rev=None
        for i,c in enumerate(chain[:h+1]):
            if c in seen: rev=i;break
            seen[c]=i
        r['rev']=rev
        p=r['pred']
        r['k']=[i for i,c in enumerate(chain[:h+3]) if c==p] if p else None
    for h in [2,4,8,12,16]:
        rr=[r for r in rows if r['kind']=='nhop' and r['size']==h]
        fw=[r for r in rr if not r['cut'] and not r['correct']]
        print(h,'acc',sum(r['correct'] for r in rr),'cut',sum(r['cut'] for r in rr),'finwrong k:',[ (r['k']) for r in fw])
        # cycle within h
        for cyc in [0,1]:
            s=[r for r in rr if (r['rev'] is not None)==bool(cyc)]
            if s: print('   cycle' if cyc else '   nocyc',len(s),'acc',sum(r['correct'] for r in s),'cut',sum(r['cut'] for r in s),'tok',sum(r['tokens'] for r in s)//len(s))
