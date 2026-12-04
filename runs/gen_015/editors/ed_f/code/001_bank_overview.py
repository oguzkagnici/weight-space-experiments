# Hypothesis: budget in knk/nhop goes to re-verification; overview of bank traces.
import json,re,collections
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen008champ_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B)]
print(len(rows), rows[0].keys())
its=reason_items()
for k in ['nhop:4:0','knk:5:0']:
    r=[x for x in rows if x['id']==k][0]
    print(its[k]['messages'][-1]['content'][:1500]); print(its[k]['meta'])
    print(r['correct'],r['cut'],r['tokens'])
    t=r['think']
    print(t[:3000].encode('ascii','replace').decode()); print('.....'); print(t[-1500:].encode('ascii','replace').decode()); print('CONTENT',r['content'][:500])
