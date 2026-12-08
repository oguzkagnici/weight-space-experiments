# Hypothesis: the parent's units give the scale conventions (bias proxy p with p.x ~ 1, w2 norms after Q8 clipping)
from wsp.editor import *
import torch,numpy as np,json
P='model.layers.23.feed_forward.'
w1=load(P+'w1.weight').float();w3=load(P+'w3.weight').float();w2=load(P+'w2.weight').float()
X=np.load('work/fwd_01/in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
A=np.load('work/an1_pos.npy'); g=A[:,2].astype(int)
xs=torch.tensor(np.asarray(X[g[::7]]).astype(np.float32))
print('x rms',xs.pow(2).mean(1).sqrt().mean().item(),'x norm',xs.norm(dim=1).mean().item())
for n in (881,5105,331,2400,5821,100,200):
    print(n,'w1 %.2f w3 %.2f w2 %.3f'%(w1[n].norm(),w3[n].norm(),w2[:,n].norm()),'w3.x mean %.3f sd %.3f'%((xs@w3[n]).mean(),(xs@w3[n]).std()),'w1.x mean %.2f sd %.2f max %.2f'%((xs@w1[n]).mean(),(xs@w1[n]).std(),(xs@w1[n]).max()))
p=w3[881]/4
print('p norm',p.norm().item(),'p.x mean sd',(xs@p).mean().item(),(xs@p).std().item())
mu=xs.mean(0); print('cos(p,mean x)',torch.cosine_similarity(p,mu,0).item(),'|mu|',mu.norm().item())
print('w2 abs: median %.4f, col norms median %.3f'%(w2.abs().median(),w2.norm(dim=0).median()))
for nm in ('post_ffn_norm','ffn_norm'):
    gg=load('model.layers.23.'+nm+'.weight').float(); print(nm,gg.abs().mean().item(),gg.min().item(),gg.max().item())
gf=load('model.embedding_norm.weight').float(); print('final',gf.abs().mean().item(),gf.min().item(),gf.max().item())
