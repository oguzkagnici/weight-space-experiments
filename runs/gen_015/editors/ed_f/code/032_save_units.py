# Hypothesis: final parameterisation of the two L23 units (S: n881 stop after final-format draft; C4: n5105 " four" over " three" when "next is 4" is present); writes the edit and reports firing on recorded inputs.
import json,sys,numpy as np,torch
from wsp.editor import *
GS=float(sys.argv[1]); G4=float(sys.argv[2]); SAVE=sys.argv[3]=='save'
P='model.layers.23.feed_forward.'
w1,w3,w2=[load_original(P+k+'.weight').float().clone() for k in ('w1','w3','w2')]
g2=load_original('model.layers.23.post_ffn_norm.weight').float().numpy(); ge=load_original('model.embedding_norm.weight').float().numpy()
E=load_original('model.embed_tokens.weight').float()
X2=np.asarray(np.load('work/fwd_02/in_model.layers.23.feed_forward.npy',mmap_mode='r'),dtype=np.float32)
lab=np.load('work/p2_lab.npy'); txt=np.load('work/p2_txt.npy'); strs=json.load(open('work/p2_strs.json'))
meta3=json.load(open('work/p3_meta.json')); X3=np.load('work/fwd_03/in_model.layers.23.feed_forward.npy').astype(np.float32)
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
# unit S
vS=np.load('work/gate_v.npy'); TS=16.0; kS=3.0
rowS=offbos(kS*(vS-TS*p)); w3S=4.0*GS*p
dS=ge*(E[one('</think>')]-E[[one(s) for s in ('But','We','Make','Let','Yes','Now','Check','Or','Thus','Hence','So','However','Wait','Actually','Double','The','Therefore','Proceed','Alternatively','Maybe')]].mean(0)).numpy()
cS=np.where(np.abs(g2)>0.03,dS/np.where(np.abs(g2)>0.03,g2,1),0.0); cS=clipcol(cS/np.linalg.norm(cS)*4.5,881)
# unit C4
v4=np.load('work/c4_v.npy'); T4=1.0; k4=6.0; kap=0.16
row4=offbos(k4*(v4-T4*p)); w34=0.27*G4*(p-kap*v4)
d4=ge*(E[one(' four')]-E[one(' three')]).numpy()
c4=np.where(np.abs(g2)>0.03,d4/np.where(np.abs(g2)>0.03,g2,1),0.0); c4=clipcol(c4/np.linalg.norm(c4)*2.25,5105)
aS=lambda X: silu(X@rowS)*(X@w3S); a4=lambda X: silu(X@row4)*(X@w34)
A=aS(X2); c=A[lab==1]
print('S: commit act quantiles p10/25/50/75/90: %s ; frac>8 %.2f >15 %.2f | others: n>8 %d n>15 %d (of %d) max %.1f min %.2f | prompt max %.2f'%(np.round(np.percentile(c,[10,25,50,75,90]),1),(c>8).mean(),(c>15).mean(),(A[lab!=1]>8).sum(),(A[lab!=1]>15).sum(),(lab!=1).sum(),A[lab!=1].max(),A.min(),A[lab==3].max()))
kindk=np.array([m['kind'] for m in json.load(open('work/p2_meta.json'))])[txt]
for kd in ('knk','nhop'):
    cc=A[(lab==1)&(kindk==kd)]; print('   ',kd,'commit n',len(cc),'median %.1f frac>8 %.2f'%(np.median(cc),(cc>8).mean()))
B=a4(X2)
print('C4: A h2-7',' '.join('%.2f'%a4(X3[sel('A',(h,))]).mean() for h in range(2,8)),'| D',' '.join('%.2f'%a4(X3[sel('D',(h,))]).mean() for h in range(2,8)),'| R4 %.2f±%.2f R8 %.2f | BG mean %.3f max %.2f min %.2f | pass2: mean %.3f p1 %.2f p99 %.2f max %.2f min %.2f'%(a4(X3[sel('R',(4,))]).mean(),a4(X3[sel('R',(4,))]).std(),a4(X3[sel('R',(8,))]).mean(),a4(X3[sel('BG')]).mean(),a4(X3[sel('BG')]).max(),a4(X3[sel('BG')]).min(),B.mean(),np.percentile(B,1),np.percentile(B,99),B.max(),B.min()))
if SAVE:
    w1[881]=torch.tensor(rowS); w3[881]=torch.tensor(w3S); w2[:,881]=torch.tensor(cS)
    w1[5105]=torch.tensor(row4); w3[5105]=torch.tensor(w34); w2[:,5105]=torch.tensor(c4)
    if G4==0: w1[5105]=0; w3[5105]=0; w2[:,5105]=0
    if GS==0: w1[881]=0; w3[881]=0; w2[:,881]=0
    for k,t in (('w1',w1),('w3',w3),('w2',w2)): print(save_edit(P+k+'.weight',t.to(torch.bfloat16)))
    print(edited())
