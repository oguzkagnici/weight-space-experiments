# Hypothesis: a gated L23 unit (slot 5821) reading the "solution settled" direction v_L and writing the S unit's (</think> - reopen openers) column closes the thinking at solution-list / all-consistent breaks
# usage: 024_buildL.py THETA K C3 [save]
from wsp.editor import *
import torch,numpy as np,json,sys
TH,K,C3=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]); SAVE=len(sys.argv)>4
P='model.layers.23.feed_forward.'
w1=load_original(P+'w1.weight').float();w3=load_original(P+'w3.weight').float();w2=load_original(P+'w2.weight').float()
p=w3[881]/4; v=torch.tensor(np.load('work/v_L.npy'))
D='work/fwd_05/'
X=torch.tensor(np.load(D+'in_model.layers.23.feed_forward.w1.npy').astype(np.float32))
lab=np.load('work/an5_lab.npy'); meta=json.load(open(D+'meta.json')); mm=json.load(open('work/req5_meta.json')); req=json.load(open('work/req5.json'))
nt=meta['n_tokens']; off=np.concatenate([[0],np.cumsum(nt)]); txt=np.repeat(np.arange(len(nt)),nt)
SLOT,KEEP=5821,2400
act=lambda n:(torch.nn.functional.silu(X[::7]@w1[n])*(X[::7]@w3[n]))
aS,aK=act(SLOT),act(KEEP); sfold=(aS*aK).sum()/(aK*aK).sum()
w2n=w2.clone(); w2n[:,KEEP]=w2[:,KEEP]+sfold*w2[:,SLOT]
b0=(SLOT//32)*32; blk=w2n[:,b0:b0+32].clone(); blk[:,SLOT-b0]=0; amax=blk.abs().max(1).values
col=w2[:,881].clone(); col=torch.maximum(torch.minimum(col,0.98*amax),-0.98*amax)
print('fold',sfold.item(),'col norm',col.norm().item(),'(S col norm',w2[:,881].norm().item(),') cos',torch.cosine_similarity(col,w2[:,881],0).item())
w2n[:,SLOT]=col
w1n=w1.clone(); w3n=w3.clone(); w1n[SLOT]=K*(v-TH*p); w3n[SLOT]=C3*p
pre=(X@w1n[SLOT]).numpy(); a=(torch.nn.functional.silu(X@w1n[SLOT])*(X@w3n[SLOT])).numpy()
aS_=(torch.nn.functional.silu(X@w1[881])*(X@w3[881])).numpy()
for name,m in (('pos nondraft',lab==2),('draft',lab==3),('bad-list',lab==4),('other think',(lab==0)|(lab==1)),('prompt',lab==-1)):
    print('%-12s n %6d fire(pre>0) %5d (%.2f) act mean %.2f max %.1f | S-unit fires %d'%(name,m.sum(),(pre[m]>0).sum(),(pre[m]>0).mean(),a[m].mean(),a[m].max(),(aS_[m]>1).sum()))
m=((lab==0)|(lab==1))&(pre>0)
idx=np.where(m)[0]; idx=idx[np.argsort(pre[idx])]
print('firing "other" positions: %d; lowest 12 and their contexts:'%len(idx))
for g in idx[:12]:
    k=txt[g]; ids=tok(req['texts'][k],add_special_tokens=False).input_ids; j=g-off[k]
    print('  pre %.1f'%pre[g],mm[k]['id'],j,'/',nt[k],repr(tok.decode(ids[max(0,j-28):j+1]))[-140:].encode('ascii','replace').decode(),'=>',repr(tok.decode(ids[j+1:j+5])))
print('new firings not already S-firing:',((pre>0)&(aS_<1)&(lab>=0)).sum(),' of total firing',((pre>0)&(lab>=0)).sum())
if SAVE:
    for nm,t in (('w1',w1n),('w3',w3n),('w2',w2n)): print(nm,save_edit(P+nm+'.weight',t))
