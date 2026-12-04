# Hypothesis: knk traces keep going after a full assignment/CONCLUSION block is first written in <think>; measure wasted tail and cut-with-solution.
import json,re,collections
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen008champ_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B)]
its=reason_items()
def first_full(r):
    """char pos of end of the first block listing all names each with a role in consecutive lines"""
    names=its[r['id']]['meta']['names']; t=r['think']
    sol=its[r['id']]['meta']['solution']
    # find sequences: for each name in order, 'Name ... knight|knave' within 60 chars, consecutive within 500 chars
    pat=r"[^\n]{0,12}?".join([]) 
    out=[]
    for m in re.finditer(re.escape(names[0]),t):
        pos=m.start(); roles=[]; ok=True; p=pos
        for nm in names:
            mm=re.compile(re.escape(nm)+r"[^\n]{0,40}?\b(knight|knave|K|N)\b",re.I).match(t,p) if nm==names[0] else re.compile(r"[^\n]{0,25}\n[^\n]{0,8}?"+re.escape(nm)+r"[^\n]{0,40}?\b(knight|knave|K|N)\b",re.I).match(t,p)
            if not mm: ok=False;break
            g=mm.group(1).lower(); 
            if '/' in t[mm.start():mm.end()+7] and 'knight/knave' in t[mm.start():mm.end()+7]: ok=False;break
            roles.append(g[0]=='k' and g!='knave'); p=mm.end()
        if ok: out.append((pos,roles==sol))
    return out
for n in (3,5,7):
    rr=[r for r in rows if r['kind']=='knk' and r['size']==n]
    fin=[r for r in rr if not r['cut']]; cut=[r for r in rr if r['cut']]
    fr=[];
    for r in fin:
        o=first_full(r); 
        if o: fr.append((o[0][0]/len(r['think']),o[0][1],len(o), r['tokens']))
    print(n,'finished',len(fin),'with block',len(fr),'mean frac of first block',sum(f[0] for f in fr)/max(1,len(fr)),'first block right',sum(f[1] for f in fr),'mean #blocks',sum(f[2] for f in fr)/max(1,len(fr)))
    print('   wasted tokens after first block (finished):',sum((1-f[0])*f[3] for f in fr)/max(1,len(fr)))
    c=[first_full(r) for r in cut]; cw=[o for o in c if o]
    print('   cut',len(cut),'with full block',len(cw),'first right',sum(o[0][1] for o in cw),'any right',sum(any(x[1] for x in o) for o in cw),'last right',sum(o[-1][1] for o in cw), 'frac pos',[round(o[0][0]/len(r['think']),2) for o,r in zip(c,cut) if o])
