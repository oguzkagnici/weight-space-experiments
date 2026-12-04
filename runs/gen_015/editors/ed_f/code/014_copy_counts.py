# Hypothesis: when the trace re-quotes the nested phrase, the number of "mentor of" repetitions it copies is often wrong (copy/induction count error).
import json,re,collections
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_%s_cap8192_det1.jsonl'
its=reason_items()
for name in ['gen008champ','base']:
  rows=[json.loads(l) for l in open(B%name)]
  for h in (2,4,8,12,16):
    c=collections.Counter(); first=collections.Counter(); n=0
    for r in rows:
        if r['kind']!='nhop' or r['size']!=h: continue
        q=its[r['id']]['messages'][-1]['content']; start=re.search(r"of (\w+)\?",q).group(1)
        ks=[len(re.findall('mentor of',m.group(0))) for m in re.finditer(r"(?:the )?mentor of (?:the mentor of )+"+start if h>1 else r"mentor of "+start, r['think'])]
        ks=[k for k in ks if k>=max(2,h-4)]
        for k in ks: c[k-h]+=1
        if ks: first[ks[0]-h]+=1
    tot=sum(c.values())
    print(name[:4],h,'copies',tot,'offset dist',{k:round(v/tot,2) for k,v in sorted(c.items())},'first copy',dict(sorted(first.items())))
