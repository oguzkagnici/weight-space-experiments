# Hypothesis: with "?" suppressed, K&K traces shorten and more finish; paired generate on rs15 ids not used for fitting
from wsp.editor import *
import json,sys
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl'
R={json.loads(l)['id']:json.loads(l) for l in open(B)}
lo,hi=int(sys.argv[1]),int(sys.argv[2]); cs=int(sys.argv[3]); out=sys.argv[4]
ids=[]
for s in (5,6,7): ids+=[f'rs15:knk:{s}:{i}' for i in range(lo,hi)]
nh=[k for k in R if ':nhop:' in k]
for h,n in ((3,2),(4,3),(5,3),(6,3)):
    ids+=sorted([k for k in nh if k.split(':')[2]==str(h)])[cs:cs+n]
assert all(i in R for i in ids) and len(ids)<=32
it=reason_items()
print(len(ids),ids)
json.dump({"type":"generate","set":"reason","model":"both","questions":ids,"cap":8192},open(out,'w'))
