# Hypothesis: at REAL first count-word positions in bank traces, the L23 MLP input separates 5/6 from 4 hops (held-out), and a count-5 gate can be silent on background tokens (prompt, early thinking, K&K, MMLU).
from wsp.editor import *
import json, re, random
R=reason_items(); random.seed(1)
cre=re.compile(r' (two|three|four|five|six|seven)\b(?= (?:levels?|steps?|times|hops?|generations?|mentors?|up|ancestors?|links?)\b)')
cre2=re.compile(r'go(?:es)? up (two|three|four|five|six|seven)\b|(two|three|four|five|six|seven) (?:levels|steps|times|hops|generations)')
texts=[]; meta=[]
def add(row,src):
    i=row['id']; m=R[i]['meta']; t=row['think']
    mm=cre2.search(t)
    if not mm: return
    w=mm.group(1) or mm.group(2); st=mm.start(1) if mm.group(1) else mm.start(2)
    full=reason_trace_text(row)
    # locate think within full text
    k=full.find(t[:200].replace('<think>','')) if False else None
    pre=render_reason(i)
    th=t[len('<think>'):] if t.startswith('<think>') else t
    cut=st-(len(t)-len(th))
    txt=pre+th[:cut].rstrip(' ')
    if len(tok.encode(txt))>2400: return
    texts.append(txt); meta.append(dict(set='C',src=src,id=i,h=m['size'],word=w,pos_char=cut))
for bp,src in [('reason_bank_gen015champ_rs15_cap8192_det1','champ'),('reason_bank_gen008champ_rs15_cap8192_det1','g8')]:
    B=[json.loads(l) for l in open(f'/home/user/weight-space-experiments/runs/shared/{bp}.jsonl')]
    for r in B:
        m=R[r['id']]['meta']
        if m['kind']=='nhop' and (m['size']>=4 or src=='champ'): add(r,src)
B=[json.loads(l) for l in open('/home/user/weight-space-experiments/runs/shared/reason_bank_gen008champ_cap8192_det1.jsonl')]
for r in B:
    m=R[r['id']]['meta']
    if m['kind']=='nhop' and m['size'] in (2,4,8): add(r,'g8b')
print(len(texts))
import collections
print(collections.Counter((m['src'],m['h'],m['word']) for m in meta))
# K&K background
B=[json.loads(l) for l in open('/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl')]
kk=[r for r in B if R[r['id']]['meta']['kind']=='knk']; random.shuffle(kk)
for r in kk[:8]:
    full=reason_trace_text(r); ids=tok.encode(full)[:1500]; texts.append(tok.decode(ids)); meta.append(dict(set='K',id=r['id']))
Q=questions(); qs=sorted(Q)[:400]; random.shuffle(qs)
for q in qs[:30]:
    texts.append(render_think(q)); meta.append(dict(set='M',id=q))
n=[len(tok.encode(t)) for t in texts]; print(len(texts),sum(n),max(n))
print(repr(texts[0][-200:]))
req={"type":"read","model":"original","texts":texts,"return":{"topk":20,"inputs":["model.layers.23.feed_forward.w1"],"positions":"all"}}
json.dump(req,open('work/req_read2.json','w')); json.dump(meta,open('work/read2_meta.json','w'))
