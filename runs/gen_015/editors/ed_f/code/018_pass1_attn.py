# Hypothesis: a few heads read the count by attending to the repeated "the mentor of" tokens (question or nearby copy); find them at the readout position.
import json,numpy as np,collections,re
from wsp.editor import *
D='work/fwd_01/'
meta=json.load(open('work/p1_meta.json')); req=json.load(open('work/p1_req.json'))['texts']
off=np.load(D+'offsets_tok.npy')
T={l:np.load(D+f'attn_last_L{l}.npy',mmap_mode='r') for l in (2,4,6,8,10,12,14,16,18,20,22)}
ids_the,ids_men,ids_of=[tok(s,add_special_tokens=False).input_ids[0] for s in (' the',' mentor',' of')]
def spans(i):
    """token positions of phrase reps in question and in trace copy: returns dict region->list of (rep_index, pos_the,pos_mentor,pos_of)"""
    ids=tok(req[i],add_special_tokens=False).input_ids; m=meta[i]; h=m['h']
    # find runs of (the mentor of)
    runs=[];k=0
    while k<len(ids)-2:
        if ids[k+1]==ids_men and ids[k+2]==ids_of and ids[k] in (ids_the,):
            run=[]
            while k<len(ids)-2 and ids[k]==ids_the and ids[k+1]==ids_men and ids[k+2]==ids_of:
                run.append((k,k+1,k+2)); k+=3
            runs.append(run)
        else: k+=1
    return ids,runs
for pr in 'AD':
    print('=== probe',pr)
    acc=collections.defaultdict(lambda: np.zeros((9,16)))  # (layer,region)-> per h
    for i,m in enumerate(meta):
        if m['probe']!=pr: continue
        ids,runs=spans(i); n=len(ids)
        assert len(runs)>=2 and len(runs[0])==m['h'], (len(runs),[len(r) for r in runs],m)
        q,c=runs[0],runs[1]
        for l,A in T.items():
            a=np.asarray(A[off[i]:off[i+1]],dtype=np.float32)
            acc[l,'q'][m['h']]+=a[[p for r in q for p in r]].sum(0)/12
            acc[l,'c'][m['h']]+=a[[p for r in c for p in r]].sum(0)/12
            acc[l,'qname'][m['h']]+=a[q[-1][2]+1]/12
            acc[l,'cname'][m['h']]+=a[c[-1][2]+1:c[-1][2]+4].sum(0)/12
    for l in T:
        for reg in ('q','c','qname','cname'):
            a=acc[l,reg]
            for hd in range(16):
                if a[4:7,hd].mean()>0.12:
                    print('L%d H%d %-5s'%(l,hd,reg),' '.join('%.2f'%a[h,hd] for h in range(1,9)))
