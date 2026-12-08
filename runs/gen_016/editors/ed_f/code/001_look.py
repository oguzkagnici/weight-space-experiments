# Hypothesis: look at cut K&K traces to see where tokens go
from wsp.editor import *
import json,sys
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B)]
R={r['id']:r for r in rows}
print(rows[0].keys())
it=reason_items()
i=sys.argv[1]
r=R[i]
print(it[i]['messages'][0]['content'])
print(it[i]['meta'])
print(r['cut'],r['tokens'])
t=r['think']
a,b=int(sys.argv[2]),int(sys.argv[3])
print(t[a:b].encode('ascii','replace').decode())
