# Hypothesis: nhop traces state an answer in <think> and keep re-checking; how often is the first/last stated answer right, and where.
import json,re,collections
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen008champ_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B)]
its=reason_items()
for h in (2,4,8,12,16):
    rr=[r for r in rows if r['kind']=='nhop' and r['size']==h]
    st=collections.Counter(); fr=[]; tail=[]
    for r in rr:
        ppl=its[r['id']]['meta']['people']; gold=its[r['id']]['meta']['gold']; t=r['think']
        ms=[(m.start(),m.group(1)) for m in re.finditer(r"[Aa]nswer(?: is|:| =|\s*would be| should be)\s*\"?\*{0,2}(\w+)",t) if m.group(1) in ppl]
        key='cut' if r['cut'] else ('right' if r['correct'] else 'wrong')
        if not ms: st[key,'none']+=1; continue
        st[key,'first_right' if ms[0][1]==gold else 'first_wrong']+=1
        st[key,'any_right' if any(m[1]==gold for m in ms) else 'never_right']+=1
        st[key,'last_right' if ms[-1][1]==gold else 'last_wrong']+=1
        if not r['cut']: fr.append(ms[0][0]/len(t)); tail.append((1-ms[0][0]/len(t))*r['tokens'])
    print(h,sorted(st.items())); 
    if fr: print('   finished: first stated at frac',round(sum(fr)/len(fr),2),'tail tokens',round(sum(tail)/len(tail)))
