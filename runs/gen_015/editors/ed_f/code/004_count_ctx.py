# Hypothesis: count is stated in a few typical phrasings; list contexts of first count word in 4/8-hop traces (parent+base).
import json,re,collections
B='/home/user/weight-space-experiments/runs/shared/reason_bank_%s_cap8192_det1.jsonl'
for name in ['gen008champ','base']:
  rows=[json.loads(l) for l in open(B%name)]
  for h,W in [(4,'three|four|five|3|4|5'),(8,'five|six|seven|eight|nine|5|6|7|8|9')]:
    for r in rows:
        if r['kind']!='nhop' or r['size']!=h: continue
        t=r['think']
        ms=list(re.finditer(r"\b(%s)\b(?! *[\.\)])"%W,t))
        ms=[m for m in ms if not re.match(r"\n\d+$",t[max(0,m.start()-1):m.end()])]
        if not ms: print(r['id'],'none');continue
        m=ms[0]
        print(name[:4],r['id'],'C' if r['correct'] else ('X' if r['cut'] else 'W'),m.start(),'|',t[max(0,m.start()-110):m.end()+25].replace('\n',' ').encode('ascii','replace').decode())
