# Hypothesis: a gated L23 unit (slot 5821, folded into 2400) that writes (alternatives - "?") where the pre-"?" direction is high lowers P("?") at self-question positions only
# usage: 011_build.py K THETA C3 [save]
from wsp.editor import *
import torch,numpy as np,json,sys
from collections import defaultdict
K,TH,C3=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]); SAVE=len(sys.argv)>4
D='work/fwd_01/'
P='model.layers.23.feed_forward.'
w1=load_original(P+'w1.weight').float();w3=load_original(P+'w3.weight').float();w2=load_original(P+'w2.weight').float()
E=load_original('model.embed_tokens.weight').float()
gf=load_original('model.embedding_norm.weight').float(); gp=load_original('model.layers.23.post_ffn_norm.weight').float()
v=torch.tensor(np.load('work/v_q.npy')); vu=v/v.norm()
p=w3[881]/4
A=np.load('work/an1_pos.npy'); g=A[:,2].astype(int); pq=A[:,4]; isq=A[:,3]>0
ti=np.load(D+'topk_ids.npy'); tv=np.load(D+'topk_logprobs.npy')
# token weights at positions with P(?)>.15
qw=defaultdict(float); aw=defaultdict(float)
dec={}
def d(i):
    if i not in dec: dec[i]=tok.decode([int(i)])
    return dec[i]
for gg in g[pq>0.15]:
    for i,lv in zip(ti[gg],tv[gg]):
        (qw if '?' in d(i) else aw)[int(i)]+=float(np.exp(lv))
qs=sorted(qw.items(),key=lambda z:-z[1]); als=sorted(aw.items(),key=lambda z:-z[1])[:12]
print('q tokens',[(d(i),round(w,1)) for i,w in qs[:12]]); print('alt tokens',[(d(i),round(w,1)) for i,w in als])
qi=torch.tensor([i for i,_ in qs]); qwt=torch.tensor([w for _,w in qs]); qwt=qwt/qwt.sum()
ai=torch.tensor([i for i,_ in als]); awt=torch.tensor([w for _,w in als]); awt=awt/awt.sum()
dres=(awt[:,None]*E[ai]).sum(0)-(qwt[:,None]*E[qi]).sum(0)
G=gf*gp; lam=0.5*G.abs().median()
c=dres*G/(G*G+lam*lam); c=c/c.norm()
# Q8 clip in column 5821's block per row
SLOT,KEEP=5821,2400
b0=(SLOT//32)*32
w2n=w2.clone()
x_s=torch.tensor(np.asarray(np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')[g[::5]]).astype(np.float32))
act=lambda n:(torch.nn.functional.silu(x_s@w1[n])*(x_s@w3[n]))
aS,aK=act(SLOT),act(KEEP); sfold=(aS*aK).sum()/(aK*aK).sum()
print('fold coef',sfold.item(),'resid rel',((aS-sfold*aK).norm()/aS.norm()).item(),'mean act',aS.mean().item())
w2n[:,KEEP]=w2[:,KEEP]+sfold*w2[:,SLOT]
blk=w2n[:,b0:b0+32].clone(); blk[:,SLOT-b0]=0
amax=blk.abs().max(1).values
NORM=2.0
col=c*NORM; col=torch.maximum(torch.minimum(col,0.98*amax),-0.98*amax)
print('col norm after clip',col.norm().item(),'cos with c',torch.cosine_similarity(col,c,0).item(),'frac clipped',(col.abs()>=0.979*amax).float().mean().item())
w2n[:,SLOT]=col
# predicted logit profile (weight arithmetic): E @ (G*col)
prof=E@(G*col)
top=prof.topk(12); bot=(-prof).topk(15)
print('most raised:',[(d(i),round(x.item(),2)) for x,i in zip(top.values,top.indices)])
print('most lowered:',[(d(i),round(-x.item(),2)) for x,i in zip(bot.values,bot.indices)])
print('profile: q mean %.2f alt mean %.2f vocab mean %.3f sd %.3f'%(prof[qi].mean(),prof[ai].mean(),prof.mean(),prof.std()))
w1n=w1.clone(); w3n=w3.clone()
w1n[SLOT]=K*(vu-TH*p); w3n[SLOT]=C3*p
# gate stats from recorded inputs (reading recorded activation along the new rows)
Xall=torch.tensor(np.asarray(np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')[:]).astype(np.float32))
a=torch.nn.functional.silu(Xall@w1n[SLOT])*(Xall@w3n[SLOT]); an=a.numpy()
np.save('work/unit_act.npy',an)
ag=an[g]
print('unit act*colnorm: at Q events mean %.2f median %.2f; at P>.15 mean %.2f; at P<.01 mean %.3f, q99 %.2f, min %.2f; frac>1: Q %.2f, P<.01 %.3f'%tuple(x*col.norm().item() if j<6 else x for j,x in enumerate([ag[isq].mean(),np.median(ag[isq]),ag[pq>.15].mean(),ag[pq<.01].mean(),np.quantile(ag[pq<.01],.99),ag.min(),(ag[isq]*col.norm().item()>1).mean(),(ag[pq<.01]*col.norm().item()>1).mean()])))
if SAVE:
    for nm,t in (('w1',w1n),('w3',w3n),('w2',w2n)): print(nm,save_edit(P+nm+'.weight',t))
