# Hypothesis: with correct labelling of the break token after a draft ('\n\n', '.\n\n', '."\n\n'), a mean-difference direction at the L23 MLP input separates it from every other token on held-out puzzles; list the top false positives.
import json,re,numpy as np,collections
from wsp.editor import *
D='work/fwd_02/'
meta=json.load(open('work/p2_meta.json')); texts=json.load(open('work/p2_req.json'))['texts']
M=json.load(open(D+'meta.json'))
X=np.asarray(np.load(D+'in_model.layers.23.feed_forward.npy',mmap_mode='r'),dtype=np.float32)
tki=np.load(D+'topk_ids.npy'); tkl=np.load(D+'topk_logprobs.npy')
nt=M['n_tokens']; off=np.concatenate([[0],np.cumsum(nt)])
its=reason_items(); THINK_END=tok.convert_tokens_to_ids('</think>')
lab=np.zeros(off[-1],dtype=np.int8); txt=np.zeros(off[-1],dtype=np.int32); strs=[None]*off[-1]; kind=np.zeros(off[-1],dtype=np.int8)
# labels: 1 commit break, 2 other break token (contains \n\n) in think, 3 prompt, 4 after </think>, 5 inside a draft (tokens of the draft block incl. its inner newlines), 6 single-newline tokens in think, 0 other
commits=[]
for ti,(m,t) in enumerate(zip(meta,texts)):
    enc=tok(t,add_special_tokens=False,return_offsets_mapping=True); ids=enc.input_ids; om=enc.offset_mapping
    txt[off[ti]:off[ti+1]]=ti; kind[off[ti]:off[ti+1]]=1 if m['kind']=='knk' else 2
    p0=t.index('<think>')+len('<think>'); pe=t.index('</think>',p0)
    mt=its[m['id']]['meta']
    if m['kind']=='knk':
        pat=r"\n".join(r"\(%d\) %s is a (knight|knave)\.?"%(i+1,re.escape(n)) for i,n in enumerate(mt['names']))
        sp=[(mm.start()+p0,mm.end()+p0) for mm in re.finditer(pat,t[p0:pe])]
    else:
        sp=[(mm.start()+p0,mm.end()+p0) for mm in re.finditer(r"[Tt]he answer is \"?\*{0,2}(\w+)\"?\.?\*{0,2}\"?",t[p0:pe]) if mm.group(1) in mt['people']]
    for k,(a,b) in enumerate(om):
        g=off[ti]+k; s=t[a:b]; strs[g]=s
        if a<p0: lab[g]=3
        elif a>=pe: lab[g]=4
        elif '\n\n' in s: lab[g]=2
        elif '\n' in s: lab[g]=6
    for (s0,e) in sp:
        for k,(a,b) in enumerate(om):
            if a>=s0 and b<=e and lab[off[ti]+k] in (0,6): lab[off[ti]+k]=5
        ks=[k for k,(a,b) in enumerate(om) if a<=e<b or a==e]
        ks=[k for k in ks if '\n\n' in t[om[k][0]:om[k][1]]]
        if not ks:
            # maybe the break token starts 1-2 chars before the regex end
            ks=[k for k,(a,b) in enumerate(om) if e-3<=a<=e and '\n\n' in t[a:b]]
        if ks:
            g=off[ti]+ks[0]; lab[g]=1
            pc=float(np.exp(tkl[g][list(tki[g]).index(THINK_END)])) if THINK_END in tki[g] else 0.0
            commits.append((g,m['kind'],pc,tok.decode([ids[ks[0]+1]])))
np.save('work/p2_lab.npy',lab); np.save('work/p2_txt.npy',txt); json.dump(strs,open('work/p2_strs.json','w'))
print(collections.Counter(lab.tolist())); print('commits',collections.Counter(c[1] for c in commits),'mean P(</think>) %.4f'%np.mean([c[2] for c in commits]),'next',collections.Counter(c[3] for c in commits).most_common(8))
tr=(txt%2==0); te=~tr; think=np.isin(lab,[0,2,5,6])
def report(v,name):
    v=v/np.linalg.norm(v); s=X@v
    for nm,mask in (('train',tr),('test',te)):
        sc=s[(lab==1)&mask]; 
        row=' '.join('%s max %.1f p99.9 %.1f'%(n_,s[(lab==l)&mask].max(),np.percentile(s[(lab==l)&mask],99.9)) for n_,l in (('brk',2),('oth',0),('draft',5),('nl',6),('prompt',3),('ans',4)))
        print(name,nm,'commit n%d mean %.1f min %.1f p10 %.1f | %s'%(len(sc),sc.mean(),sc.min(),np.percentile(sc,10),row))
    return v,s
mC=X[(lab==1)&tr].mean(0)
dirs={'brk':mC-X[(lab==2)&tr].mean(0),'all':mC-X[think&tr&(lab!=1)].mean(0),'draft':mC-X[(lab==5)&tr].mean(0)}
for n_,v in dirs.items(): report(v,n_)
def unit(v): return v/np.linalg.norm(v)
for a,b,c in ((1,1,0),(1,1,1),(1,.5,1),(1,0,1),(2,1,1)):
    v=a*unit(dirs['brk'])+b*unit(dirs['all'])+c*unit(dirs['draft']); v,s=report(v,'mix %s'%str((a,b,c)))
v=unit(dirs['brk'])+unit(dirs['all'])+unit(dirs['draft']); v=unit(v); s=X@v
idx=np.argsort(-np.where(lab==1,-99,s))[:25]
print('top non-commit scores:'); 
for g in idx: print('  %.1f lab%d txt%d %r <- %r'%(s[g],lab[g],txt[g],strs[g],''.join(strs[max(g-12,0):g])[-50:]))
np.save('work/p2_dirs.npy',np.stack([dirs['brk'],dirs['all'],dirs['draft']]))
