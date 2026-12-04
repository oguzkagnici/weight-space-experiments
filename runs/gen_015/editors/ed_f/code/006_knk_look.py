# Hypothesis: knk budget goes to re-verification; look at paragraph openers of one finished and one cut 5-person trace.
import json,re,collections
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen008champ_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B)]
its=reason_items()
kn=[r for r in rows if r['kind']=='knk' and r['size']==5]
fin=sorted([r for r in kn if not r['cut']],key=lambda r:r['tokens'])
for r in [fin[len(fin)//2], [r for r in kn if r['cut']][0]]:
    print('=====',r['id'],r['correct'],r['cut'],r['tokens'])
    print(its[r['id']]['messages'][-1]['content'][:900])
    ps=r['think'].split('\n\n')
    print(len(ps),'paragraphs')
    for i,p in enumerate(ps):
        print(i,len(p),'|',p[:110].replace('\n',' / ').encode('ascii','replace').decode())
