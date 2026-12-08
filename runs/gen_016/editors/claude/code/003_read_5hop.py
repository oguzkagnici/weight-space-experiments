# Hypothesis: even with an exact 5-repeat restatement, the model decides on 4 steps; inspect where the count is stated.
from wsp.editor import *
import json, re, sys
R=reason_items()
B=[json.loads(l) for l in open('/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl')]
pat=re.compile(r'(?:the mentor of )+', re.I)
n=0
for r in B:
    m=R[r['id']]['meta']
    if m['kind']=='nhop' and m['size']==int(sys.argv[1]) and not r['cut']:
        reps=[s.lower().count('mentor of') for s in pat.findall(r['think'])]
        reps=[x for x in reps if x>=2]
        if reps and reps[0]==int(sys.argv[2]):
            n+=1
            if n!=int(sys.argv[3]): continue
            t=r['think']
            print(r['id'], r['tokens'], 'reps',reps[:20])
            print(t[:int(sys.argv[4])].encode('ascii','replace').decode())
            break
