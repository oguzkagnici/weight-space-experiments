# Hypothesis: an early stylistic choice (first ~1500 chars) predicts whether a K&K trace finishes; find n-grams associated with cut
from wsp.editor import *
import json,re,numpy as np
from collections import Counter,defaultdict
S='/home/user/weight-space-experiments/runs/shared/'
it=reason_items()
rows=[]
for f,tag in (('reason_bank_gen015champ_rs15_cap8192_det1.jsonl','p'),('reason_bank_base_cap8192_det1.jsonl','b'),('reason_bank_gen008champ_cap8192_det1.jsonl','g8')):
    for l in open(S+f):
        r=json.loads(l)
        m=it[r['id']]['meta']
        if m['kind']=='knk' and m['size']>=5: rows.append((tag,m['size'],r))
for l in open('work/fwd_04/gen_4_edited.jsonl'):
    r=json.loads(l)
    if ':knk:' in r['id']: rows.append(('e4',it[r['id']]['meta']['size'],r))
print(Counter((t,s) for t,s,_ in rows)); print('cut rate',Counter((t,s,r['cut']) for t,s,r in rows))
N=int(__import__('sys').argv[1]) if len(__import__('sys').argv)>1 else 1500
def grams(t):
    w=re.findall(r"[A-Za-z']+|[^\sA-Za-z]",t)
    names=set()
    g=set()
    for n in (1,2,3):
        for i in range(len(w)-n+1): g.add(' '.join(w[i:i+n]))
    return g
feat=defaultdict(lambda:[0,0,0,0]) # present&cut, present&fin, 
tot=[0,0]
for tag,s,r in rows:
    names=it[r['id']]['meta']['names']
    t=(r['think'] or '')[:N]
    for nm in names: t=t.replace(nm,'NAME')
    c=int(r['cut']); tot[c]+=1
    for g in grams(t): feat[g][c]+=1
print('tot fin,cut',tot)
res=[]
for g,(f,c,_,_) in feat.items():
    n=f+c
    if n<25 or n>sum(tot)-25: continue
    pc=c/n; rest=(tot[1]-c)/(sum(tot)-n)
    se=np.sqrt(pc*(1-pc)/n+rest*(1-rest)/(sum(tot)-n))
    res.append(((pc-rest)/se,g,n,round(pc,2),round(rest,2)))
res.sort()
print('FINISH-associated:'); [print('  ',x) for x in res[:22]]
print('CUT-associated:'); [print('  ',x) for x in res[-22:]]
