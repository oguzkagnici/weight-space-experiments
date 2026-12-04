# Hypothesis: explicit "Let's count" episodes in 4-hop traces show how the count goes wrong (fencepost vs perception).
import json,re
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen008champ_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B)]
for rid in ['nhop:4:9','nhop:4:13','nhop:4:25','nhop:4:22','nhop:4:17']:
    r=[x for x in rows if x['id']==rid][0]; t=r['think']
    m=re.search(r"three (steps|levels)|four (steps|levels)",t)
    print('=====',rid,'correct',r['correct'],r['tokens']); print(t[max(0,m.start()-500):m.start()+1100].encode('ascii','replace').decode())
