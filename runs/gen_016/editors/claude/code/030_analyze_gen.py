# Hypothesis: with the count units, 5/6-hop chains state five/six first and answer the 5th/6th mentor; 4-hop chains keep "four" and stay right.
from wsp.editor import *
import json, re, sys, glob, collections
R=reason_items()
k=sys.argv[1]; D=f'work/fwd_{int(k):02d}/'
qre=re.compile(r'Who is ((?:the mentor of )+)([A-Z][a-z]+)\?')
cre=re.compile(r'go(?:es)? up (two|three|four|five|six|seven)\b|\b(two|three|four|five|six|seven) (?:levels|steps|times|hops|generations)')
def chain(i):
    txt=render_reason(i); F=dict(re.findall(r"([A-Z][a-z]+)'s mentor is ([A-Z][a-z]+)\.", txt)); m=qre.search(txt); h=m.group(1).count('mentor'); c=[m.group(2)]
    for _ in range(h): c.append(F[c[-1]])
    return c,h
rows={}
for f in sorted(glob.glob(D+'gen_*_*.jsonl')):
    mdl=f.split('_')[-1].split('.')[0]
    for l in open(f):
        r=json.loads(l); rows.setdefault(r['id'],{})[mdl]=r
print(D, len(rows), 'keys', list(next(iter(rows.values())).keys()))
ex=next(iter(rows.values())); print({m:list(v.keys()) for m,v in ex.items()})
tab=collections.Counter()
for i,d in sorted(rows.items()):
    m=R[i]['meta']
    if m['kind']!='nhop': 
        line=[i]
        for mdl in ['original','edited']:
            r=d.get(mdl); 
            if r: line.append(f"{mdl[:4]} ok={r.get('correct')} cut={r.get('cut')} tok={r.get('tokens')}")
        print(' '.join(map(str,line))); continue
    c,h=chain(i); line=[i]
    for mdl in ['original','edited']:
        r=d.get(mdl)
        if not r: continue
        a=re.findall(r'answer is\s*\**\s*([A-Z][a-z]+)', r.get('content') or '')
        a=a[-1] if a else None; kk=c.index(a) if a in c else -1
        w=cre.search(r.get('think') or ''); w=(w.group(1) or w.group(2)) if w else '-'
        line.append(f"{mdl[:4]}: ok={r.get('correct')} cut={r.get('cut')} k={kk} first={w} tok={r.get('tokens')}")
        tab[(h,mdl,'right')]+=int(bool(r.get('correct'))); tab[(h,mdl,'first_'+w)]+=1
    print(' | '.join(line))
for key in sorted(tab): print(key, tab[key])
