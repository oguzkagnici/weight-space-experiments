# Hypothesis: C4 rewritten as "suppress ' three' (mild ' four' boost) where next-is-4 is present" removes the unwanted 'four' boost at counts >= 5; S unchanged. Saves edit E2.
import json,sys,numpy as np,torch
from wsp.editor import *
ALPHA=float(sys.argv[1]); NORM=float(sys.argv[2]); SAVE=sys.argv[3]=='save'
P='model.layers.23.feed_forward.'
w1,w3,w2=[load_original(P+k+'.weight').float().clone() for k in ('w1','w3','w2')]
g2=load_original('model.layers.23.post_ffn_norm.weight').float().numpy(); ge=load_original('model.embedding_norm.weight').float().numpy()
E=load_original('model.embed_tokens.weight').float()
X2=np.asarray(np.load('work/fwd_02/in_model.layers.23.feed_forward.npy',mmap_mode='r'),dtype=np.float32)
meta3=json.load(open('work/p3_meta.json')); L3=lambda n: np.load('work/fwd_03/'+n+'.npy').astype(np.float32)
X3=L3('in_model.layers.23.feed_forward'); x3=L3('out_model.layers.23.feed_forward'); h24=L3('h24')
def sel(kind,hs=None): return np.array([i for i,m in enumerate(meta3) if m['kind']==kind and (hs is None or m['h'] in hs)])
def one(s):
    i=tok(s,add_special_tokens=False).input_ids; assert len(i)==1,(s,i); return i[0]
w2[:,331]+=0.989*w2[:,881]+1.010*w2[:,5105]
def clipcol(c,j):
    b0=(j//32)*32; blk=w2[:,b0:b0+32].abs().clone(); blk[:,j-b0]=0
    lim=0.98*blk.max(1).values.numpy(); return np.clip(c,-lim,lim)
p=np.load('work/gate_p.npy'); xb=X2[0]
offbos=lambda v: v-(v@xb)/(xb@xb)*xb
silu=lambda z: z/(1+np.exp(-np.clip(z,-60,60)))
vS=np.load('work/gate_v.npy'); rowS=offbos(3.0*(vS-16.0*p)); w3S=4.0*p
dS=ge*(E[one('</think>')]-E[[one(s) for s in ('But','We','Make','Let','Yes','Now','Check','Or','Thus','Hence','So','However','Wait','Actually','Double','The','Therefore','Proceed','Alternatively','Maybe')]].mean(0)).numpy()
cS=np.where(np.abs(g2)>0.03,dS/np.where(np.abs(g2)>0.03,g2,1),0.0); cS=clipcol(cS/np.linalg.norm(cS)*4.5,881)
v4=np.load('work/c4_v.npy'); row4=offbos(6.0*(v4-1.0*p)); w34=0.27*(p-0.16*v4)
d4=ge*(ALPHA*E[one(' four')]-E[one(' three')]).numpy()
c4=np.where(np.abs(g2)>0.03,d4/np.where(np.abs(g2)>0.03,g2,1),0.0); c4c=clipcol(c4/np.linalg.norm(c4)*NORM,5105)
print('C4 column norm %.2f cos to ideal %.3f'%(np.linalg.norm(c4c),c4c@c4/np.linalg.norm(c4c)/np.linalg.norm(c4)))
idx=np.concatenate([sel('A',(4,)),sel('R',(4,))]); x=x3[idx]; h=h24[idx]
for a in (0.5,1.0,1.25):
    yo=g2*x/np.sqrt((x**2).mean(1,keepdims=True)); xn=x+a*c4c; yn=g2*xn/np.sqrt((xn**2).mean(1,keepdims=True)); hn=h-yo+yn
    dl=(ge*hn/np.sqrt((hn**2).mean(1,keepdims=True))-ge*h/np.sqrt((h**2).mean(1,keepdims=True)))
    f=lambda s: float((dl@E[one(s)].numpy()).mean())
    print('  act %.2f: dlogit three %+.2f four %+.2f five %+.2f " the" %+.2f "3" %+.2f "4" %+.2f " third" %+.2f " fourth" %+.2f " two" %+.2f'%(a,f(' three'),f(' four'),f(' five'),f(' the'),f('3'),f('4'),f(' third'),f(' fourth'),f(' two')))
if SAVE:
    w1[881]=torch.tensor(rowS); w3[881]=torch.tensor(w3S); w2[:,881]=torch.tensor(cS)
    w1[5105]=torch.tensor(row4); w3[5105]=torch.tensor(w34); w2[:,5105]=torch.tensor(c4c)
    for k,t in (('w1',w1),('w3',w3),('w2',w2)): print(save_edit(P+k+'.weight',t.to(torch.bfloat16)))
