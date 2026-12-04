# Hypothesis (gate before generating): edited vs original — P(</think>) at draft-end breaks (held-out odd texts) up; four-vs-three at held-out A probes and real 4-hop statements up; other positions unchanged; no </think> before a solution in cut traces.
import json,numpy as np,collections,sys
from wsp.editor import *
D=sys.argv[1] if len(sys.argv)>1 else 'work/fwd_04/'
meta=json.load(open('work/p4_meta.json')); texts=json.load(open('work/p4_req.json'))['texts']
M=json.load(open(D+'meta.json')); nt=M['n_tokens']; off=np.concatenate([[0],np.cumsum(nt)])
ti=np.load(D+'topk_ids.npy'); tl=np.load(D+'topk_logprobs.npy'); lp=np.load(D+'token_logprobs.npy')
TE=tok.convert_tokens_to_ids('</think>')
pclose=np.where(ti==TE,np.exp(tl),0).sum(1)
lab=np.load('work/p2_lab.npy'); txt=np.load('work/p2_txt.npy'); strs=json.load(open('work/p2_strs.json'))
n2=len(lab); assert off[34]==n2
pc=pclose[:n2]
m2=json.load(open('work/p2_meta.json')); kindk=np.array([m['kind'] for m in m2])[txt]
for nm,mask in (('even(fit) texts',txt%2==0),('odd (held-out) texts',txt%2==1)):
    for kd in ('knk','nhop'):
        c=pc[(lab==1)&mask&(kindk==kd)]
        print('S %s %s: commits n %d P(</think>) mean %.3f median %.3f frac>0.5 %.2f frac>0.1 %.2f'%(nm,kd,len(c),c.mean(),np.median(c),(c>.5).mean(),(c>.1).mean()))
oth=(lab!=1)&(lab!=3)&(lab!=4)
idx=np.where(oth&(pc>0.1))[0]; print('non-commit think positions with P(</think>)>0.1: %d of %d'%(len(idx),oth.sum()))
for g in idx[np.argsort(-pc[idx])][:40]: print('   P %.2f txt%d lab%d %r <- %r'%(pc[g],txt[g],lab[g],strs[g],''.join(strs[max(g-16,0):g])[-70:]))
# first position in each trace where P(</think>)>0.3: fraction of think elapsed and whether a draft was written before
print('first P(</think>)>0.3 per trace (token index / think length; preceded by a commit-labelled draft?)')
for t in range(34):
    sl=slice(off[t],off[t+1]); th=np.where((lab[sl]!=3)&(lab[sl]!=4))[0]; hit=[k for k in th if pc[off[t]+k]>0.3]
    if hit:
        k=hit[0]; firstc=[kk for kk in th if lab[off[t]+kk]==1]
        print('   txt%d %s%d: at %d of %d think tokens; first exact-draft break at %s; ctx %r'%(t,m2[t]['kind'],m2[t]['size'],k-th[0],len(th),firstc[0]-th[0] if firstc else None,''.join(strs[off[t]+max(k-10,0):off[t]+k+1])[-60:]))
    else: print('   txt%d %s%d: never'%(t,m2[t]['kind'],m2[t]['size']))
# unrelated positions: token logprob change vs original (pass 2)
lp0=np.load('work/fwd_02/token_logprobs.npy'); 
# align: token_logprobs has n_tokens-1 per text
d=[];posl=[]
o0=0;o1=0
for t in range(34):
    n=nt[t]-1; a=lp[o1:o1+n]; b=lp0[o0:o0+n]; d.append(a-b); posl.append(lab[off[t]:off[t]+n]); o0+=n;o1+=n
d=np.concatenate(d); posl=np.concatenate(posl)
print('token logprob change (edited-original) on 34 traces: mean %.4f mean|.| %.4f; |d|>0.5: %d, |d|>2: %d of %d; by label of the PREDICTING position:'%(d.mean(),np.abs(d).mean(),(np.abs(d)>.5).sum(),(np.abs(d)>2).sum(),len(d)))
for l,nm in ((1,'commit'),(2,'other breaks'),(0,'other think'),(5,'draft tokens'),(6,'newlines'),(3,'prompt'),(4,'answer')):
    x=d[posl==l]; print('    %-12s n %6d mean %+.4f mean|d| %.4f max|d| %.2f n(|d|>0.5) %d'%(nm,len(x),x.mean(),np.abs(x).mean(),np.abs(x).max(),(np.abs(x)>.5).sum()))
# C4: A probes & R statements (last position of each text)
def numP(row_ids,row_lp):
    out={}
    for w in (' three',' four',' five',' two',' six'):
        i=tok(w,add_special_tokens=False).input_ids[0]; out[w]=float(np.where(row_ids==i,np.exp(row_lp),0).sum())
    return out
t1i=np.load('work/fwd_01/topk_ids.npy'); t1l=np.load('work/fwd_01/topk_logprobs.npy'); t3i=np.load('work/fwd_03/topk_ids.npy'); t3l=np.load('work/fwd_03/topk_logprobs.npy')
res=collections.defaultdict(list)
for k,m in enumerate(meta):
    if m['set'] not in ('A','R'): continue
    g=off[k+1]-1; new=numP(ti[g],tl[g]); old=numP(t1i[m['src']],t1l[m['src']]) if m['set']=='A' else numP(t3i[m['src']],t3l[m['src']])
    key=(m['set'],m['h']) if m['set']=='A' else ('R',m['h'],'said-'+m['said'])
    res[key].append([old[' three'],old[' four'],old[' five'],new[' three'],new[' four'],new[' five']])
for key in sorted(res,key=str):
    a=np.array(res[key]).mean(0); print('C4',key,'n',len(res[key]),'P(three,four,five) original %.2f %.2f %.2f -> edited %.2f %.2f %.2f'%tuple(a))
# cut traces: any P(</think>)>0.05
for k,m in enumerate(meta):
    if m['set']!='cut': continue
    seg=pclose[off[k]:off[k+1]]; hit=np.where(seg>0.05)[0]
    ids=tok(texts[k],add_special_tokens=False).input_ids
    print('cut',m['id'],'positions with P(</think>)>0.05:',len(hit),[(int(h),round(float(seg[h]),2),tok.decode(ids[max(0,h-12):h+1])[-50:]) for h in hit[:4]])
