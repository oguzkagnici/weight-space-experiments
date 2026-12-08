# Hypothesis: on 5-6 hop chains the restatements of the question are mostly 4 repeats long and the stated count is "four"; measure over all bank traces.
from wsp.editor import *
import json, re, collections
R=reason_items()
def load(p): return [json.loads(l) for l in open(p)]
banks={'champ_rs15':'/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl',
       'g8_rs15':'/home/user/weight-space-experiments/runs/shared/reason_bank_gen008champ_rs15_cap8192_det1.jsonl',
       'g8_270':'/home/user/weight-space-experiments/runs/shared/reason_bank_gen008champ_cap8192_det1.jsonl'}
pat=re.compile(r'(?:the mentor of )+', re.I)
def ans(r):
    m=re.findall(r'answer is\s*\**\s*([A-Z][a-z]+)', r['content'] or '')
    return m[-1] if m else None
def chain(meta, R_id):
    # follow mentors
    txt=render_reason(R_id)
    facts=dict(re.findall(r"([A-Z][a-z]+)'s mentor is ([A-Z][a-z]+)\.", txt))
    q=re.search(r'Who is ((?:the mentor of )+)([A-Z][a-z]+)\?', txt)
    start=q.group(2); h=q.group(1).count('mentor')
    c=[start]
    for i in range(h): c.append(facts[c[-1]])
    return c, h
for bn,p in banks.items():
    B=load(p)
    tab=collections.defaultdict(lambda: collections.Counter())
    for r in B:
        m=R[r['id']]['meta']
        if m['kind']!='nhop': continue
        c,h=chain(m,r['id'])
        a=ans(r)
        k = c.index(a) if a in c else -1
        res = 'cut' if r['cut'] else ('right' if a==m['gold'] else f'k{k}')
        tab[h][res]+=1
        # restatement counts inside think
        reps=[s.lower().count('mentor of') for s in pat.findall(r['think'])]
        reps=[x for x in reps if x>=2]
        if reps:
            tab[h]['first_rep=%d'%reps[0]]+=1
    print('==',bn)
    for h in sorted(tab):
        print(h, dict(sorted(tab[h].items())))
