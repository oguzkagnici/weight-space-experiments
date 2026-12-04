# Hypothesis: two gated L23 MLP units (n881: close <think> at the break after a final-format answer draft; n5105: " four" over " three" where the residual already carries "next is 4") can be written with the intended firing pattern on recorded inputs.
import json,sys,numpy as np,torch
from wsp.editor import *
KS=float(sys.argv[1]) if len(sys.argv)>1 else 1.0     # stop-unit strength multiplier
K4=float(sys.argv[2]) if len(sys.argv)>2 else 1.0     # four-unit strength multiplier
SAVE=len(sys.argv)>3 and sys.argv[3]=='save'
P='model.layers.23.feed_forward.'
w1,w3,w2=[load_original(P+k+'.weight').float().clone() for k in ('w1','w3','w2')]
g2=load_original('model.layers.23.post_ffn_norm.weight').float().numpy(); ge=load_original('model.embedding_norm.weight').float().numpy()
E=load_original('model.embed_tokens.weight').float()
X2=np.asarray(np.load('work/fwd_02/in_model.layers.23.feed_forward.npy',mmap_mode='r'),dtype=np.float32)
lab=np.load('work/p2_lab.npy'); txt=np.load('work/p2_txt.npy'); strs=json.load(open('work/p2_strs.json'))
meta3=json.load(open('work/p3_meta.json'))
L3=lambda n: np.load('work/fwd_03/'+n+'.npy').astype(np.float32)
X3=L3('in_model.layers.23.feed_forward'); x3=L3('out_model.layers.23.feed_forward'); h24=L3('h24')
def sel(kind,hs=None): return np.array([i for i,m in enumerate(meta3) if m['kind']==kind and (hs is None or m['h'] in hs)])
tid=lambda s: tok(s,add_special_tokens=False).input_ids
def one(s):
    i=tid(s); assert len(i)==1,(s,i); return i[0]
# ---- fold duplicates into n331
w2[:,331]+=0.989*w2[:,881]+1.010*w2[:,5105]
def clipcol(c,j):
    b0=(j//32)*32; blk=w2[:,b0:b0+32].abs().clone(); blk[:,j-b0]=0
    lim=0.98*blk.max(1).values.numpy(); return np.clip(c,-lim,lim),lim
p=np.load('work/gate_p.npy'); xb=X2[0]; assert strs[0]=='<|startoftext|>'
def offbos(v):   # remove the BOS-token input direction from a gate row
    return v-(v@xb)/(xb@xb)*xb
# ---- unit S (n881)
vS=np.load('work/gate_v.npy'); TS=16.0; kS=3.0
rowS=offbos(kS*(vS-TS*p)); w3S=p.copy()
zS=X2@rowS; aS=zS/(1+np.exp(-zS))*(X2@w3S)
dS=ge*(E[one('</think>')]-E[[one(s) for s in ('But','We','Make','Let','Yes','Now','Check','Or','Thus','Hence','So','However','Wait','Actually','Double','The','Therefore','Proceed','Alternatively','Maybe')]].mean(0)).numpy()
cS=np.where(np.abs(g2)>0.03,dS/np.where(np.abs(g2)>0.03,g2,1),0.0)
# ---- unit C4 (n5105)
v4=np.load('work/c4_v.npy'); T4=1.0; k4=1.0; kap=0.16
row4=offbos(k4*(v4-T4*p)); w34=p-kap*v4
z4=X2@row4; a4=z4/(1+np.exp(-z4))*(X2@w34)
d4=ge*(E[one(' four')]-E[one(' three')]).numpy()
c4=np.where(np.abs(g2)>0.03,d4/np.where(np.abs(g2)>0.03,g2,1),0.0)
# ---- scale columns: predicted logit effect on recorded (x, h24) samples
def predict(c,a,idx,up,down):
    x=x3[idx]; h=h24[idx]
    yo=g2*x/np.sqrt((x**2).mean(1,keepdims=True)); xn=x+a*c; yn=g2*xn/np.sqrt((xn**2).mean(1,keepdims=True))
    hn=h-yo+yn
    lo=(ge*h/np.sqrt((h**2).mean(1,keepdims=True))); ln=(ge*hn/np.sqrt((hn**2).mean(1,keepdims=True)))
    Eu=E[up].numpy(); 
    if down is None:
        Lo=lo@E.numpy().T; Ln=ln@E.numpy().T
        return (Ln[:,up]-np.max(np.delete(Ln,up,1),1)), (Lo[:,up]-Lo.max(1))
    return (ln-lo)@(Eu-E[down].numpy())
bg=sel('BG')
cSc,limS=clipcol(cS/np.abs(cS).max()*1.0,881)   # direction scaled to hit the clip on most coordinates? first normalise to unit max then clip
print('unit S column: |c| before clip %.2f after %.2f, cos %.3f, frac clipped %.2f'%(np.linalg.norm(cS/np.abs(cS).max()),np.linalg.norm(cSc),cSc@cS/np.linalg.norm(cSc)/np.linalg.norm(cS),(np.abs(cS/np.abs(cS).max())>limS).mean()))
# choose a milder scaling so that the direction is preserved (cos>=0.9)
for sc in (0.02,0.05,0.1,0.2,0.4):
    cc,_=clipcol(cS/np.linalg.norm(cS)*sc*45,881); print('   target norm %.2f -> %.2f cos %.3f'%(sc*45,np.linalg.norm(cc),cc@cS/np.linalg.norm(cc)/np.linalg.norm(cS)))
cSc,_=clipcol(cS/np.linalg.norm(cS)*0.1*45,881)
for a in (2,5,10,20,40,80):
    m,m0=predict(cSc,a,bg,one('</think>'),None)
    print('   S act %5.1f: </think> margin over best other: median %.1f p10 %.1f (orig median %.1f)'%(a,np.median(m),np.percentile(m,10),np.median(m0)))
c4c,_=clipcol(c4/np.linalg.norm(c4)*0.05*45,5105); print('unit C4 column norm %.2f cos %.3f'%(np.linalg.norm(c4c),c4c@c4/np.linalg.norm(c4c)/np.linalg.norm(c4)))
for a in (0.5,1,2,4):
    d=predict(c4c,a,np.concatenate([sel('A',(4,)),sel('R',(4,))]),one(' four'),one(' three')); print('   C4 act %.1f: d(logit four - three) mean %.2f sd %.2f'%(a,d.mean(),d.std()))
np.savez('work/units_tmp.npz',rowS=rowS,w3S=w3S,cSc=cSc,row4=row4,w34=w34,c4c=c4c)
print('S act stats on pass-2: commits a: mean %.2f p10 %.2f | others max %.2f, n>1: %d ; min act (leak) %.3f'%(aS[lab==1].mean(),np.percentile(aS[lab==1],10),aS[lab!=1].max(),(aS[lab!=1]>1).sum(),aS.min()))
print('   first 4 prompt tokens z:',zS[:4], 'a:',aS[:4])
a34=lambda X: (lambda z: z/(1+np.exp(-z))*(X@w34))(X@row4)
print('C4 act: A h2-7',' '.join('%.2f'%a34(X3[sel('A',(h,))]).mean() for h in range(2,8)),'| D',' '.join('%.2f'%a34(X3[sel('D',(h,))]).mean() for h in range(2,8)),'| R4 %.2f±%.2f R8 %.2f | BG mean %.3f max %.2f | pass2 all: mean %.3f p99 %.2f max %.2f min %.2f'%(a34(X3[sel('R',(4,))]).mean(),a34(X3[sel('R',(4,))]).std(),a34(X3[sel('R',(8,))]).mean(),a34(X3[bg]).mean(),a34(X3[bg]).max(),a4.mean(),np.percentile(a4,99),a4.max(),a4.min()))
print('   first 4 prompt tokens z4:',z4[:4])
