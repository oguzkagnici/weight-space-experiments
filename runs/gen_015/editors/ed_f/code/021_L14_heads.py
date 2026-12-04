# Hypothesis: L14 heads read the count by spreading attention over the question's repeated phrase tokens (mass per repetition ~constant -> saturating sum).
import json,numpy as np,collections
from wsp.editor import *
D='work/fwd_01/'
meta=json.load(open('work/p1_meta.json')); req=json.load(open('work/p1_req.json'))['texts']
off=np.load(D+'offsets_tok.npy'); A14=np.load(D+'attn_last_L14.npy',mmap_mode='r')
ids_the,ids_men,ids_of=[tok(s,add_special_tokens=False).input_ids[0] for s in (' the',' mentor',' of')]
def runs_of(ids):
    runs=[];k=0
    while k<len(ids)-2:
        if ids[k]==ids_the and ids[k+1]==ids_men and ids[k+2]==ids_of:
            run=[]
            while k<len(ids)-2 and ids[k]==ids_the and ids[k+1]==ids_men and ids[k+2]==ids_of: run.append(k); k+=3
            runs.append(run)
        else: k+=1
    return runs
for pr in 'AD':
  for hd in (0,15,12,14,2,9):
    print('probe',pr,'L14 H%d: attention per question-rep j (sum over the/mentor/of) | name | "?" ; then by token type for h=6'%hd)
    for h in (2,3,4,5,6,8):
        acc=np.zeros(h+2); typ=np.zeros(3); n=0
        for i,m in enumerate(meta):
            if m['probe']!=pr or m['h']!=h: continue
            ids=tok(req[i],add_special_tokens=False).input_ids; q=runs_of(ids)[0]
            a=np.asarray(A14[off[i]:off[i+1],hd],dtype=np.float32)
            for j,k in enumerate(q): acc[j]+=a[k:k+3].sum(); typ+=a[k:k+3]
            acc[h]+=a[q[-1]+3]; acc[h+1]+=a[q[-1]+4]; n+=1
        print('   h%d'%h,' '.join('%.2f'%x for x in acc[:h]/n),'| %.2f | %.2f'%(acc[h]/n,acc[h+1]/n),'| sum %.2f'%(acc[:h].sum()/n),'| the/mentor/of %.2f %.2f %.2f'%tuple(typ/n))
