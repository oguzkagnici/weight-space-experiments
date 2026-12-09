# Hypothesis: (refined detector, 3 banks) the first full role list is correct in >=95% of traces, so closing right after it is safe
from wsp.editor import *
import json,re,numpy as np,sys
it=reason_items()
def full_lists(t,names,sol):
    out=[]
    pat=re.compile(r'\b('+'|'.join(names)+r')\b([^.\n?]{0,25}?)\b(knight|knave)\b(/kn|\?| ?\(K\) ?=>| indicator| if)?', re.I)
    ms=[m for m in pat.finditer(t)]
    i=0
    while i<len(ms):
        if ms[i].group(1)==names[0]:
            ok=True; roles=[ms[i].group(3).lower()]; j=i; bad=bool(ms[i].group(4))
            for k in range(1,len(names)):
                j+=1
                if j>=len(ms) or ms[j].group(1)!=names[k] or ms[j].start()-ms[j-1].end()>60: ok=False;break
                roles.append(ms[j].group(3).lower()); bad|=bool(ms[j].group(4))
            if ok and not bad:
                out.append((ms[i].start(),ms[j].end(),[r=='knight' for r in roles]==list(sol),'(1)' in t[max(0,ms[i].start()-6):ms[i].start()]))
                i=j
        i+=1
    return out
if __name__=='__main__':
    S='/home/user/weight-space-experiments/runs/shared/'
    for f in ('reason_bank_gen015champ_rs15_cap8192_det1.jsonl','reason_bank_gen008champ_cap8192_det1.jsonl','reason_bank_base_cap8192_det1.jsonl'):
        st=dict(n=0,cut=0,haslist=0,first_ok=0,first_bad=0,cut_first_ok=0,cut_first_bad=0,fin_right=0,nlists=0,lists_ok=0);rem=[];bad=[];pos=[]
        for l in open(S+f):
            r=json.loads(l); m=it[r['id']]['meta']
            if m['kind']!='knk' or m['size']<5: continue
            t=r['think'] or r['raw']; n=len(t); st['n']+=1; st['cut']+=r['cut']
            fl=full_lists(t,m['names'],m['solution'])
            st['nlists']+=len(fl); st['lists_ok']+=sum(x[2] for x in fl)
            if not fl: continue
            st['haslist']+=1; a,b,ok,dr=fl[0]
            st['first_ok' if ok else 'first_bad']+=1
            if r['cut']: st['cut_first_ok' if ok else 'cut_first_bad']+=1
            pos.append(b/n*r['tokens'])
            if ok: rem.append((n-b)/n*r['tokens'])
            else: bad.append((r['id'],r['cut'],repr(t[a-120:b+160]).encode('ascii','replace').decode()[:420]))
        print(f[:28],st,'first list at token mean %.0f; tokens after first-ok list mean %.0f'%(np.mean(pos),np.mean(rem)))
        for b in bad[:int(sys.argv[1])]: print('   BAD',b)
