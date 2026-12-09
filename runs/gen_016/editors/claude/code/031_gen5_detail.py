# Hypothesis: after the unit makes the model say "five", it still answers the 4th mentor because its own (one-short) restatement or a repeated-phrase enumeration overrides the count.
from wsp.editor import *
import json, re
R=reason_items()
pat=re.compile(r'(?:the mentor of )+', re.I)
cre=re.compile(r'\b(three|four|five|six)\b (?:levels|steps|times|hops|generations|mentors)|go(?:es)? up (three|four|five|six)\b')
import sys; K=sys.argv[1]
for mdl in ['original','edited']:
    print('==',mdl)
    for l in open(f'work/fwd_0{K}/gen_{K}_{mdl}.jsonl'):
        r=json.loads(l); h=R[r['id']]['meta']['size']
        if h<5: continue
        t=r['think'] or ''
        reps=[s.lower().count('mentor of') for s in pat.findall(t)]; reps=[x for x in reps if x>=2]
        words=[(m.group(1) or m.group(2)) for m in cre.finditer(t)]
        wc={w:words.count(w) for w in ['three','four','five','six']}
        print(f"{r['id']:18s} ok={r['correct']} cut={r['cut']} tok={r['tokens']} reps(first 8)={reps[:8]} words={wc} last3={words[-3:]}")
