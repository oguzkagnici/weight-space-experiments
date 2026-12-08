# Hypothesis: writing -E["?"] projected off the embeddings of the tokens predicted where the gate fires suppresses "?" without re-ranking the alternatives (v1 turned "." into " (" at 166 positions)
# usage: 013_build2.py K THETA C3 NALT [save]
from wsp.editor import *
import torch,numpy as np,json,sys
from collections import defaultdict
K,TH,C3,NALT=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); SAVE=len(sys.argv)>5
D='work/fwd_01/'
P='model.layers.23.feed_forward.'
w1=load_original(P+'w1.weight').float();w3=load_original(P+'w3.weight').float();w2=load_original(P+'w2.weight').float()
E=load_original('model.embed_tokens.weight').float()
gf=load_original('model.embedding_norm.weight').float(); gp=load_original('model.layers.23.post_ffn_norm.weight').float()
v=torch.tensor(np.load('work/v_q.npy')); vu=v/v.norm()
p=w3[881]/4
A=np.load('work/an1_pos.npy'); g=A[:,2].astype(int); pq=A[:,4]; isq=A[:,3]>0
ti=np.load(D+'topk_ids.npy'); tv=np.load(D+'topk_logprobs.npy')
Xall=torch.tensor(np.asarray(np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')[:]).astype(np.float32))
s=(Xall@vu).numpy()[g]
dec={}
def d(i):
    if i not in dec: dec[i]=tok.decode([int(i)])
    return dec[i]
qw=defaultdict(float); aw=defaultdict(float)
for gg in g[s>TH]:
    for i,lv in zip(ti[gg],tv[gg]):
        (qw if '?' in d(i) else aw)[int(i)]+=float(np.exp(lv))
qs=sorted(qw.items(),key=lambda z:-z[1]); als=sorted(aw.items(),key=lambda z:-z[1])[:NALT]
print('alt tokens',[(d(i),round(w)) for i,w in als[:30]], 'alt mass covered %.2f'%(sum(w for _,w in als)/sum(aw.values())))
qi=torch.tensor([i for i,_ in qs]); qwt=torch.tensor([w for _,w in qs]); qwt=qwt/qwt.sum()
ai=torch.tensor([i for i,_ in als])
G=gf*gp; lam=0.5*G.abs().median()
c=-(qwt[:,None]*E[qi]).sum(0)*G/(G*G+lam*lam)
B=(E[ai]*G[None,:])                     # effective read-out rows of the alternatives
B=torch.cat([B,(E.mean(0)*G)[None,:]])
Q,_=torch.linalg.qr(B.T)                # orthonormal basis of their span
proj=lambda x: x-Q@(Q.T@x)
SLOT,KEEP=5821,2400
b0=(SLOT//32)*32
w2n=w2.clone()
x_s=Xall[g[::5]]
act=lambda n:(torch.nn.functional.silu(x_s@w1[n])*(x_s@w3[n]))
aS,aK=act(SLOT),act(KEEP); sfold=(aS*aK).sum()/(aK*aK).sum()
w2n[:,KEEP]=w2[:,KEEP]+sfold*w2[:,SLOT]
blk=w2n[:,b0:b0+32].clone(); blk[:,SLOT-b0]=0
amax=blk.abs().max(1).values
NORM=1.4
col=proj(c); 
for it in range(6):
    col=col/col.norm()*NORM
    col=torch.maximum(torch.minimum(col,0.98*amax),-0.98*amax)
    if it<5: col=proj(col)
col=torch.maximum(torch.minimum(col,0.98*amax),-0.98*amax)
print('fold',sfold.item(),'col norm',col.norm().item(),'frac at clip',(col.abs()>=0.979*amax).float().mean().item())
w2n[:,SLOT]=col
prof=E@(G*col)
top=prof.topk(10); bot=(-prof).topk(12)
print('most raised:',[(d(i),round(x.item(),2)) for x,i in zip(top.values,top.indices)])
print('most lowered:',[(d(i),round(-x.item(),2)) for x,i in zip(bot.values,bot.indices)])
print('profile: q wmean %.3f | alt: mean %.4f max|.| %.4f | vocab mean %.4f sd %.4f'%((prof[qi]*qwt).sum(),prof[ai].mean(),prof[ai].abs().max(),prof.mean(),prof.std()))
print('   "?" %.3f "." %.3f " (" %.3f ".\\n\\n" %.3f'%tuple(prof[tok(x,add_special_tokens=False).input_ids[0]].item() for x in ['a?','a.','a (','a.\n\n']) , [d(tok(x,add_special_tokens=False).input_ids[-1]) for x in ['a?','a.','a (','a.\n\n']])
w1n=w1.clone(); w3n=w3.clone()
w1n[SLOT]=K*(vu-TH*p); w3n[SLOT]=C3*p
a=torch.nn.functional.silu(Xall@w1n[SLOT])*(Xall@w3n[SLOT]); an=a.numpy()
np.save('work/unit_act_v2.npy',an)
ag=an[g]
print('unit act: at Q events mean %.2f median %.2f frac>0.3 %.2f; P>.15 mean %.2f; P<.01: mean %.3f q99 %.2f frac>0.3 %.3f; min %.2f'%(ag[isq].mean(),np.median(ag[isq]),(ag[isq]>.3).mean(),ag[pq>.15].mean(),ag[pq<.01].mean(),np.quantile(ag[pq<.01],.99),(ag[pq<.01]>.3).mean(),ag.min()))
print('share of P(?) mass at positions with act>0.3: %.2f'%(pq[ag>.3].sum()/pq.sum()))
if SAVE:
    for nm,t in (('w1',w1n),('w3',w3n),('w2',w2n)): print(nm,save_edit(P+nm+'.weight',t))
