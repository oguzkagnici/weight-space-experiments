# Hypothesis: the first full role list a K&K trace writes is (almost) always correct, and ~900+ tokens of re-verification follow it; 1/3 of cut traces already contain it
from wsp.editor import *
import json,re,numpy as np,sys
it=reason_items()
def full_lists(t,names,sol):
    out=[]
    pat=re.compile(r'\b('+'|'.join(names)+r')\b([^.\n]{0,40}?)\b(knight|knave)\b(/kn)?', re.I)
    ms=[m for m in pat.finditer(t)]
    i=0
    while i<len(ms):
        if ms[i].group(1)==names[0]:
            ok=True; roles=[ms[i].group(3).lower()]; j=i; fmt=bool(ms[i].group(4))
            for k in range(1,len(names)):
                j+=1
                if j>=len(ms) or ms[j].group(1)!=names[k] or ms[j].start()-ms[j-1].end()>150: ok=False;break
                roles.append(ms[j].group(3).lower()); fmt|=bool(ms[j].group(4))
            if ok and not fmt:
                seg=t[ms[i].start():ms[j].end()]
                cond=bool(re.search(r'\b(if|If|either|or|\?)\b',seg))
                out.append((ms[i].start(),ms[j].end(),[r=='knight' for r in roles]==list(sol),'(1)' in t[max(0,ms[i].start()-6):ms[i].start()], cond))
                i=j
        i+=1
    return out
def run(path,label):
    rows=[json.loads(l) for l in open(path)]
    st=dict(n=0,haslist=0,first_ok=0,first_bad=0,cut_with_ok=0,cut=0,first_is_draft=0); rem=[];ex=[];remfin=[]
    for r in rows:
        m=it[r['id']]['meta']
        if m['kind']!='knk' or m['size']<5: continue
        t=r['think'] or r['raw']; n=len(t); st['n']+=1; st['cut']+=r['cut']
        fl=[x for x in full_lists(t,m['names'],m['solution']) if not x[4]]
        if not fl: continue
        st['haslist']+=1
        a,b,ok,draft,_=fl[0]
        st['first_ok' if ok else 'first_bad']+=1; st['first_is_draft']+=draft
        if ok:
            rem.append((n-b)/n*r['tokens']); 
            if not r['cut']: remfin.append((n-b)/n*r['tokens'])
            if r['cut']: st['cut_with_ok']+=1
            if len(ex)<int(sys.argv[1]) and not draft: ex.append((r['id'],r['cut'],t[a-200:b+260]))
        else:
            print('  BAD first list',r['id'],'cut',r['cut'],repr(t[a-150:b+100])[:500])
    print(label,st,'tokens after first correct list: mean %.0f median %.0f; finished only mean %.0f'%(np.mean(rem),np.median(rem),np.mean(remfin)))
    for e in ex: print('  EX',e[0],e[1],repr(e[2]).encode('ascii','replace').decode()[:900])
S='/home/user/weight-space-experiments/runs/shared/'
run(S+'reason_bank_gen015champ_rs15_cap8192_det1.jsonl','parent rs15')
