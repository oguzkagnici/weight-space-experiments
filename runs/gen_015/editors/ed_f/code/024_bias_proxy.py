# Hypothesis: a bias proxy built from the most constant coordinates of the L23 MLP input has a much smaller CV than the mean direction (CV .23), giving a sharp gate threshold.
import json,numpy as np
D='work/fwd_02/'
X=np.asarray(np.load(D+'in_model.layers.23.feed_forward.npy',mmap_mode='r'),dtype=np.float32)
lab=np.load('work/p2_lab.npy'); txt=np.load('work/p2_txt.npy')
tr=(txt%2==0)
mu=X[tr].mean(0); sd=X[tr].std(0); r=np.abs(mu)/sd
print('top |mu|/sd',np.sort(r)[-10:])
for K in (1,2,4,8,16,32,64,2048):
    idx=np.argsort(-r)[:K]; p=np.zeros(2048,dtype=np.float32); p[idx]=mu[idx]/(mu[idx]**2).sum()
    z=X[~tr]@p; zc=X[(lab==1)&~tr]@p; zp=X[(lab==3)&~tr]@p
    print(K,'test mean %.3f sd %.3f min %.3f max %.3f | commit mean %.3f sd %.3f | prompt min %.3f max %.3f | |p| %.3f'%(z.mean(),z.std(),z.min(),z.max(),zc.mean(),zc.std(),zp.min(),zp.max(),np.linalg.norm(p)))
# weighted by precision (inverse variance weights on coordinates: p_i ∝ mu_i/sd_i^2) -- a per-coordinate statistic, no joint fit
p=mu/sd**2; p/= (p@mu); z=X[~tr]@p; zc=X[(lab==1)&~tr]@p; zp=X[(lab==3)&~tr]@p
print('ivw test mean %.3f sd %.3f min %.3f max %.3f | commit mean %.3f sd %.3f | prompt min %.3f max %.3f |p| %.3f'%(z.mean(),z.std(),z.min(),z.max(),zc.mean(),zc.std(),zp.min(),zp.max(),np.linalg.norm(p)))
np.save('work/p2_proxy_ivw.npy',p)
