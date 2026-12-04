# Hypothesis: the model miscounts the nested "the mentor of" (4 -> 3) early in the trace; count sentences.
import json,re,collections
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_%s_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B%'gen008champ')]
W='one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|\d+'
for h in [2,4,8]:
  print('=====',h)
  for r in rows:
    if r['kind']!='nhop' or r['size']!=h: continue
    t=r['think']
    ms=[(m.start(),m.group(0)) for m in re.finditer(r"\b(%s)[- ]?(?:th |rd |nd |st )?(steps?|hops?|levels?|times|mentors?|\"?the mentor of|nest|generations|layers|occurrences|\"of\")"%W,t)]
    first=t[:230].replace('\n',' ').encode('ascii','replace').decode()
    cnt=collections.Counter(m[1].split()[0].split('-')[0] for m in ms)
    print(r['id'],'C' if r['correct'] else ('X' if r['cut'] else 'W'),r['tokens'],'first@',ms[0] if ms else None,dict(cnt.most_common(4)))
    if h==4: print('    ',first)
