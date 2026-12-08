# Hypothesis: in K&K traces the full assignment is usually written (and right) well before the end; the rest is per-statement verification. Cut traces may already hold the right assignment before the cut.
from wsp.editor import *
import json, re, collections, numpy as np
R=reason_items()
def blocks(t):
    # sliding blocks: paragraphs and pairs of consecutive paragraphs
    ps=t.split('\n\n'); pos=[];p=0
    for x in ps: pos.append(p); p+=len(x)+2
    for i in range(len(ps)):
        yield pos[i], ps[i]
        if i+1<len(ps): yield pos[i], ps[i]+'\n\n'+ps[i+1]
def assign(block,names):
    out=[]
    for nm in names:
        m=re.findall(re.escape(nm)+r'[^\n]{0,25}?\b(knight|knave)',block)
        if not m: return None
        out.append(m[-1]=='knight')
    return out
for bp in ['reason_bank_gen015champ_rs15_cap8192_det1','reason_bank_gen008champ_rs15_cap8192_det1']:
    B=[json.loads(l) for l in open(f'/home/user/weight-space-experiments/runs/shared/{bp}.jsonl')]
    tab=collections.defaultdict(list)
    for r in B:
        m=R[r['id']]['meta']
        if m['kind']!='knk': continue
        t=r['think']; L=len(t); first=None; firstright=None; nfull=0
        for p,b in blocks(t):
            a=assign(b,m['names'])
            if a is None: continue
            # skip the statement section: require not containing quotes
            if '"' in b: continue
            nfull+=1
            if first is None: first=(p,a==m['solution'])
            if a==m['solution'] and firstright is None: firstright=p
        tab[(m['size'],r['cut'])].append((first[0]/L if first else None, first[1] if first else None, firstright/L if firstright is not None else None, nfull))
    print('==',bp)
    for k in sorted(tab):
        v=tab[k]; has=[x for x in v if x[0] is not None]
        print(k,'n',len(v),'has_full_list',len(has),'first_list_right',sum(1 for x in has if x[1]),
              'mean frac pos first list %.2f'%np.mean([x[0] for x in has]) if has else '',
              'right list anywhere',sum(1 for x in v if x[2] is not None), 'mean pos right %.2f'%np.mean([x[2] for x in v if x[2] is not None]) if any(x[2] is not None for x in v) else '')
