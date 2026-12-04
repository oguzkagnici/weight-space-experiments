# Hypothesis: after an exact-format draft in <think> the model mostly reopens; list what follows drafts and what precedes </think>.
import json,re,collections
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_%s_cap8192_det1.jsonl'
its=reason_items()
def drafts(r):
    t=r['think']; meta=its[r['id']]['meta']; out=[]
    if r['kind']=='knk':
        names=meta['names']
        pat=r"\n".join(r"\(%d\) %s is a (knight|knave)\.?"%(i+1,re.escape(n)) for i,n in enumerate(names))
        for m in re.finditer(pat,t): out.append(m.end())
    else:
        for m in re.finditer(r"[Tt]he answer is \"?\*{0,2}(\w+)\"?\.?\*{0,2}\"?",t):
            if m.group(1) in meta['people']: out.append(m.end())
    return out
rows=[json.loads(l) for l in open(B%'gen008champ')]
for kind in ('knk','nhop'):
    nxt=collections.Counter(); last=collections.Counter(); endc=collections.Counter(); n=0; ntok=[]
    for r in rows:
        if r['kind']!=kind: continue
        t=r['think']; d=drafts(r)
        for i,e in enumerate(d):
            rest=t[e:]; n+=1
            if rest.strip()=='' : nxt['<END>']+=1
            else:
                w=rest[:2].replace('\n','/')+'|'+' '.join(rest.strip().split()[:2]); nxt[w]+=1
        if not r['cut']:
            endc[t[-60:].replace('\n','/')[-40:]]+=1
            if d: last[ 'draft_is_last_thing' if t[d[-1]:].strip()=='' else 'text_after_last_draft']+=1
            if d and t[d[-1]:].strip()!='' : ntok.append(len(tok(t[d[-1]:],add_special_tokens=False).input_ids))
    print(kind,'drafts',n); print('  next:',nxt.most_common(25)); print('  ',last, 'tokens after last draft',sorted(ntok)); print('  endings:',endc.most_common(8))
    r0=[r for r in rows if r['kind']==kind and not r['cut']][0]; print(repr(r0['raw'][-500:]))
