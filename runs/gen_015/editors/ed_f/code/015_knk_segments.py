# Hypothesis: knk budget split: setup (before first case/assume), search, post-solution; compare cut vs finished per size; "Wait" density.
import json,re,collections,numpy as np
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen008champ_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B)]
for n in (3,5,7):
    for cut in (0,1):
        rr=[r for r in rows if r['kind']=='knk' and r['size']==n and r['cut']==cut]
        if not rr: continue
        S=[];W=[];C=[];RS=[];DC=[];contra=[]
        for r in rr:
            t=r['think']; L=len(t); tk=r['tokens']
            m=re.search(r"\b(Case 1|Case A|Assume|Suppose|Let's assume|Let's suppose|Option 1|If we assume)\b",t)
            S.append((m.start()/L if m else 1.0)*tk)
            W.append(len(re.findall(r"\bWait\b|\bwait\b",t))); C.append(len(re.findall(r"\n\s*\**Case ",t)))
            RS.append(len(re.findall(r"(?i)let's (re-?evaluate|re-?examine|re-?check|re-?consider|redo|start over|restart|re-?derive|recompute|double-check|verify)",t)))
            DC.append(len(re.findall(r"(?i)contradiction|inconsistent|impossible",t)))
        print(n,'cut' if cut else 'fin',len(rr),'setup tok %.0f'%np.mean(S),'Wait %.1f'%np.mean(W),'Case-heads %.1f'%np.mean(C),'re-X %.1f'%np.mean(RS),'contradiction words %.1f'%np.mean(DC),'tokens %.0f'%np.mean([r['tokens'] for r in rr]))
