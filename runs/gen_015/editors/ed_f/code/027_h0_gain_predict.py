# Hypothesis: scaling L14.H0's o_proj columns by gamma raises the layer-14 count code in the weak (A-like, real-trace) contexts toward the D-like level with small change of the block output at background positions (arithmetic on recorded o_proj inputs).
import json,numpy as np
from wsp.editor import *
D='work/fwd_03/'
meta=json.load(open('work/p3_meta.json'))
L=lambda n: np.load(D+n+'.npy').astype(np.float32)
def sel(kind,h=None): return np.array([i for i,m in enumerate(meta) if m['kind']==kind and (h is None or m['h']==h)])
Z=L('in_model.layers.14.self_attn.o_proj'); Wo=load_original('model.layers.14.self_attn.o_proj.weight').float().numpy()
gop=load_original('model.layers.14.post_operator_norm.weight').float().numpy(); u=np.load('work/count_u15.npy')
tot=Z@Wo.T; H0=Z[:,:128]@Wo[:,:128].T
blk=lambda t: gop*t/np.sqrt((t**2).mean(1,keepdims=True))
old=blk(tot)
print('share of H0 in block output norm: |H0|/|tot| A/D/R/BG',[round(float((np.linalg.norm(H0[s],axis=1)/np.linalg.norm(tot[s],axis=1)).mean()),2) for s in (sel('A'),sel('D'),sel('R'),sel('BG'))])
h14=L('h14'); print('|block out| %.2f |h14| %.2f'%(np.linalg.norm(old,axis=1).mean(),np.linalg.norm(h14,axis=1).mean()))
for g in (1.0,1.25,1.5,2.0,3.0):
    new=blk(tot+(g-1)*H0); c=new@u
    cosbg=np.mean([np.dot(old[i],new[i])/np.linalg.norm(old[i])/np.linalg.norm(new[i]) for i in sel('BG')])
    dn=np.linalg.norm((new-old)[sel('BG')],axis=1).mean()
    print('gamma %.2f | A h2..7:'%g,' '.join('%+.2f'%c[sel('A',h)].mean() for h in range(2,8)),'| D:',' '.join('%+.2f'%c[sel('D',h)].mean() for h in range(2,8)),'| R4 %+.2f R8 %+.2f | BG mean %+.2f sd %.2f, cos(old,new) %.3f, |delta| %.2f'%(c[sel('R',4)].mean(),c[sel('R',8)].mean(),c[sel('BG')].mean(),c[sel('BG')].std(),cosbg,dn))
# where does H0 attend at background positions? attention mass is unknown, but its output norm tells activity
print('H0 out norm: A %.3f D %.3f R %.3f BG %.3f (p90 %.3f)'%tuple([np.linalg.norm(H0[s],axis=1).mean() for s in (sel('A'),sel('D'),sel('R'),sel('BG'))]+[np.percentile(np.linalg.norm(H0[sel('BG')],axis=1),90)]))
