# Hypothesis: in finished-wrong 5-6-hop traces the model often computes the gold (5th/6th mentor) but then settles on the 4th because of the count.
from wsp.editor import *
import json, re, collections
R=reason_items()
qre=re.compile(r'Who is ((?:the mentor of )+)([A-Z][a-z]+)\?')
def chain(i):
    txt=render_reason(i); F=dict(re.findall(r"([A-Z][a-z]+)'s mentor is ([A-Z][a-z]+)\.", txt)); m=qre.search(txt); h=m.group(1).count('mentor'); c=[m.group(2)]
    for _ in range(h): c.append(F[c[-1]])
    return c,h,F
for bp in ['reason_bank_gen015champ_rs15_cap8192_det1']:
    B=[json.loads(l) for l in open(f'/home/user/weight-space-experiments/runs/shared/{bp}.jsonl')]
    for h0 in [5,6]:
        cnt=collections.Counter()
        for r in B:
            if not r['id'].startswith(f'rs15:nhop:{h0}:'): continue
            c,h,F=chain(r['id']); t=r['think']
            # "X's mentor is Y" claims about chain members in thinking: which depth reached
            reached=max([k for k in range(1,h+1) if re.search(re.escape(c[k-1])+r"'?s? mentor (?:is|=) "+re.escape(c[k]),t) or (c[k-1]+' -> '+c[k]) in t or (c[k-1]+' ? '+c[k]) in t] or [0])
            cnt[f'reached{reached}']+=1
            words=re.findall(r'\b(three|four|five|six|seven)\b (?:levels|steps|times|hops|generations|mentors)',t)
            cnt['first_word_'+(words[0] if words else 'none')]+=1
            if any(w in ['five','six'] for w in words): cnt['ever_says_5or6']+=1
            # position of the first mention of the gold M_h
            cnt['gold_mentioned']+= (c[h] in t)
        print(h0, dict(sorted(cnt.items())))
