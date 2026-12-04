# Hypothesis: the paragraph break right after an exact-format draft answer inside <think> is linearly separable at the L23 MLP input from all other positions (mean-difference direction, held-out puzzles).
import json,re,numpy as np,collections
from wsp.editor import *
D='work/fwd_02/'
meta=json.load(open('work/p2_meta.json')); texts=json.load(open('work/p2_req.json'))['texts']
M=json.load(open(D+'meta.json')); print(M['files'])
X=np.load(D+[f for f in M['files'] if f.startswith('in')][0]+'.npy',mmap_mode='r')
lp=np.load(D+'token_logprobs.npy'); tki=np.load(D+'topk_ids.npy'); tkl=np.load(D+'topk_logprobs.npy')
nt=M['n_tokens']; off=np.concatenate([[0],np.cumsum(nt)])
its=reason_items(); THINK_END=tok.convert_tokens_to_ids('</think>')
lab=np.zeros(off[-1],dtype=np.int8)   # 1 commit (draft-end break), 2 other "\n\n", 3 prompt, 0 other
txt_of=np.zeros(off[-1],dtype=np.int32); info=[]
for ti,(m,t) in enumerate(zip(meta,texts)):
    enc=tok(t,add_special_tokens=False,return_offsets_mapping=True); ids=enc.input_ids; om=enc.offset_mapping
    assert len(ids)==nt[ti]
    txt_of[off[ti]:off[ti+1]]=ti
    p0=t.index('<think>')+len('<think>'); pe=t.index('</think>',p0) if '</think>' in t[p0:] else len(t)
    mt=its[m['id']]['meta']
    if m['kind']=='knk':
        pat=r"\n".join(r"\(%d\) %s is a (knight|knave)\.?"%(i+1,re.escape(n)) for i,n in enumerate(mt['names']))
        ends=[mm.end() for mm in re.finditer(pat,t[p0:pe])]
    else:
        ends=[mm.end() for mm in re.finditer(r"[Tt]he answer is \"?\*{0,2}(\w+)\"?\.?\*{0,2}\"?",t[p0:pe]) if mm.group(1) in mt['people']]
    ends=[e+p0 for e in ends]
    for k,(a,b) in enumerate(om):
        g=off[ti]+k
        if a<p0: lab[g]=3
        elif a>=pe: lab[g]=4
        elif t[a:b].startswith('\n\n') or t[a:b]=='\n\n': lab[g]=2
    for e in ends:
        # token whose start == e (the token right after the draft)
        ks=[k for k,(a,b) in enumerate(om) if a==e]
        if not ks:
            ks=[k for k,(a,b) in enumerate(om) if a<e<b]   # draft end inside a token (e.g. '."\n\n')
            info.append((ti,'inside',repr(t[om[ks[0]][0]:om[ks[0]][1]]) if ks else None)); 
            if not ks: continue
        k=ks[0]; g=off[ti]+k; tokstr=t[om[k][0]:om[k][1]]
        nxt=ids[k+1] if k+1<len(ids) else -1
        if '\n\n' in tokstr:
            lab[g]=1
            pclose=float(np.exp(tkl[g][list(tki[g]).index(THINK_END)])) if THINK_END in tki[g] else 0.0
            info.append((ti,m['kind'],m['size'],k,repr(tokstr),tok.decode([nxt]) if nxt>=0 else None,round(pclose,3)))
        elif ids[k]==THINK_END or (k<len(ids) and t[om[k][0]:].startswith('</think>')):
            info.append((ti,m['kind'],'draft directly followed by </think>',repr(tokstr)))
        else: info.append((ti,m['kind'],'other-follow',repr(tokstr)))
np.save('work/p2_lab.npy',lab); np.save('work/p2_txt.npy',txt_of)
print(collections.Counter(lab.tolist()))
c=[i for i in info if len(i)==7]; print('commit points',len(c)); print(collections.Counter((i[1],i[5]) for i in c).most_common(30))
print('P(</think>) at commit: mean %.3f; where next is </think>: %s'%(np.mean([i[6] for i in c]),[i[6] for i in c if i[5]=='</think>']))
print([i for i in info if len(i)!=7][:20])
# direction: train = even text index puzzles, test = odd
Xf=np.asarray(X,dtype=np.float32)
tr=(txt_of%2==0); te=~tr
mu_all=Xf[lab!=3].mean(0); 
d=Xf[(lab==1)&tr].mean(0)-Xf[(lab==2)&tr].mean(0)   # vs other paragraph breaks
d2=Xf[(lab==1)&tr].mean(0)-Xf[((lab==0)|(lab==2))&tr].mean(0)
for name,v in (('vs breaks',d),('vs all think',d2)):
    v=v/np.linalg.norm(v); s=Xf@v
    for nm,mask in (('train',tr),('test',te)):
        sc=s[(lab==1)&mask]; bb=s[(lab==2)&mask]; aa=s[(lab==0)&mask]; pp=s[(lab==3)&mask]
        print(name,nm,'commit n%d mean %.2f min %.2f | breaks mean %.2f p99 %.2f max %.2f | other mean %.2f p99.9 %.2f max %.2f | prompt max %.2f'%(len(sc),sc.mean(),sc.min(),bb.mean(),np.percentile(bb,99),bb.max(),aa.mean(),np.percentile(aa,99.9),aa.max(),pp.max()))
np.save('work/p2_dir_breaks.npy',d); np.save('work/p2_dir_all.npy',d2); np.save('work/p2_mu.npy',mu_all)
print('rms of input',float(np.sqrt((Xf**2).mean())), 'norm mu',np.linalg.norm(mu_all), 'proj on mu: mean %.3f sd %.3f'%((Xf@mu_all/np.linalg.norm(mu_all)**2).mean(),(Xf@mu_all/np.linalg.norm(mu_all)**2).std()))
