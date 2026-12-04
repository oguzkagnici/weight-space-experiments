# Hypothesis: the edited traces close <think> right after the first final-format draft (S) and state "three" less at 4 hops (C4); paired outcome table and where each edited trace first differs.
import json,re,sys,collections
from wsp.editor import *
k=sys.argv[1]
ld=lambda m: {r['id']:r for r in map(json.loads,open(f'work/fwd_{int(k):02d}/gen_{k}_{m}.jsonl'))}
O=ld('original'); Ed=ld('edited'); its=reason_items()
tab=collections.Counter(); rows=[]
for i in Ed:
    o,e=O[i],Ed[i]
    a,b=o['raw'],e['raw']; n=min(len(a),len(b)); d=next((j for j in range(n) if a[j]!=b[j]),n)
    st=lambda r: 'R' if r['correct'] else ('X' if r['cut'] else 'W')
    tab[(i.rsplit(':',1)[0],st(o)+'>'+st(e))]+=1
    # edited: text just before </think>
    th=e['think']; tail=th[-70:].replace('\n','/')
    rows.append((i,st(o),st(e),o['tokens'],e['tokens'],d,a[max(0,d-50):d+25].replace('\n','/'),b[d:d+25].replace('\n','/'),tail))
for key in sorted(tab): print(key,tab[key])
tot=len(Ed); print('orig acc %.3f edited acc %.3f | cut %d -> %d | mean tokens %.0f -> %.0f'%(sum(O[i]['correct'] for i in Ed)/tot,sum(Ed[i]['correct'] for i in Ed)/tot,sum(O[i]['cut'] for i in Ed),sum(Ed[i]['cut'] for i in Ed),sum(O[i]['tokens'] for i in Ed)/tot,sum(Ed[i]['tokens'] for i in Ed)/tot))
both=[i for i in Ed if O[i]['correct'] and Ed[i]['correct']]
if both: print('both right n %d: tokens %.0f -> %.0f'%(len(both),sum(O[i]['tokens'] for i in both)/len(both),sum(Ed[i]['tokens'] for i in both)/len(both)))
for r in rows:
    print('%-14s %s>%s tok %5d>%5d div@%5d | ...%s || ORIG: %s || ED: %s || ED-END: %s'%(r[0],r[1],r[2],r[3],r[4],r[5],r[6][-50:].encode('ascii','replace').decode(),r[6][-0:][len(r[6])-25:].encode('ascii','replace').decode() if False else O[r[0]]['raw'][r[5]:r[5]+25].replace('\n','/').encode('ascii','replace').decode(),r[7].encode('ascii','replace').decode(),r[8].encode('ascii','replace').decode()))
# count words in nhop traces
for nm,S in (('orig',O),('edit',Ed)):
    c=collections.Counter()
    for i in Ed:
        if 'nhop' in i:
            m=re.search(r"\b(one|two|three|four|five|six|seven|\d)[- ](steps?|levels?|times)\b",S[i]['think'])
            c[m.group(1) if m else None]+=1
    print(nm,'first count statement in nhop traces:',dict(c))
