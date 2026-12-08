# Hypothesis: 5-6 hop chain failures come from the model restating/planning with 4 "mentor of"s; look at how traces begin.
from wsp.editor import *
import json
R=reason_items()
bank=[json.loads(l) for l in open('/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl')]
print(len(bank), list(bank[0].keys()))
it=R[bank[0]['id']]; print(it['meta']); print(render_reason(bank[0]['id'])[-600:])
for r in bank:
    m=R[r['id']]['meta']
    if m['kind']=='nhop' and m['size']==5:
        print('=====',r['id'],r['cut'],r['tokens'], m['gold'])
        print(r['think'][:1500].encode('ascii','replace').decode())
        print('...CONTENT:', r['content'][-200:].encode('ascii','replace').decode())
        break
