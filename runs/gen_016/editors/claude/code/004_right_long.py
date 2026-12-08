# Hypothesis: the rare right 5-6 hop answers use an explicit per-repeat enumeration; find how they count.
from wsp.editor import *
import json, re
R=reason_items()
for bp in ['reason_bank_gen015champ_rs15_cap8192_det1','reason_bank_gen008champ_rs15_cap8192_det1']:
    B=[json.loads(l) for l in open(f'/home/user/weight-space-experiments/runs/shared/{bp}.jsonl')]
    for r in B:
        m=R[r['id']]['meta']
        if m['kind']=='nhop' and m['size']>=5 and not r['cut']:
            a=re.findall(r'answer is\s*\**\s*([A-Z][a-z]+)', r['content'] or '')
            if a and a[-1]==m['gold']:
                t=r['think']
                print('=====',bp[12:20],r['id'],r['tokens'])
                for w in ['five','six','fifth','sixth','5th','6th','M5','M6','Step 5','(5)']:
                    i=t.find(w)
                    if i>=0: print(' ',w,'@',i, repr(t[max(0,i-200):i+100].encode('ascii','replace').decode()))
