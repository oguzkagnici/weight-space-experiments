# (v4: gate adds -GAM*r6 'copy already >=6' term, threshold pct Q; run on top of v2) Hypothesis: adding a gated "keep copying" unit (L23, repurposed quietest neuron) that pushes " the" over name tokens at " of" positions where the question has more repeats than the copy (k=4/5) removes the one-short restatements that override the count units.
from wsp.editor import *
import json, numpy as np, torch
import sys
A=float(sys.argv[3]) if len(sys.argv)>3 else 20.0; UP=float(sys.argv[4]) if len(sys.argv)>4 else 3.0; W2NORM=4.0; Q=int(sys.argv[1]) if len(sys.argv)>1 else 95; GAM=float(sys.argv[2]) if len(sys.argv)>2 else 0.0
pfx='model.layers.23.feed_forward.'
w1=load(pfx+'w1.weight').clone(); w3=load(pfx+'w3.weight').clone(); w2=load(pfx+'w2.weight').clone()   # current edit = v2
used={1228,3401,3793,6986,881,5105,331,2400,5821}
cn=w2.norm(dim=0)*w1.norm(dim=1).clamp_min(1e-6)**0*1.0
order=torch.argsort(w2.norm(dim=0)); j=[int(i) for i in order if int(i) not in used][0]
print('repurpose neuron',j,'w2 col norm %.3f w1 %.3f w3 %.3f'%(float(w2[:,j].norm()),float(w1[j].norm()),float(w3[j].norm())))
F=np.load('work/copy_feats.npy').astype(np.float64); recs=json.load(open('work/copy_recs.json'))
h=np.array([r['h'] for r in recs]); k=np.array([r['k'] for r in recs])
sel=(k>=4)&(k<=5)&(h>=4)&(h<=6); y=h>k
q=np.load('work/biasq_k100.npy'); g=np.load('work/dK.npy')+1.0*np.load('work/rK.npy')-GAM*np.load('work/r6.npy')
t=np.percentile(((F@g)/(F@q))[sel&~y],Q)
row=A*(g-t*q)
w1[j]=torch.tensor(row,dtype=torch.float32); w3[j]=torch.tensor(UP*q,dtype=torch.float32)
E=load('model.embed_tokens.weight'); gF=load('model.embedding_norm.weight').double(); gP=load('model.layers.23.post_ffn_norm.weight').double()
THE=tok.encode(' the')[0]; stops=np.load('work/stop_next_tokens.npy')
v=(E[THE].double()-E[torch.tensor(stops)].double().mean(0))*gF*gP; del E; v=v/v.norm()*W2NORM
blk=(j//32)*32; others=torch.cat([w2[:,blk:j],w2[:,j+1:blk+32]],1).abs().max(1).values.double()
lim=0.98*others; vc=torch.maximum(torch.minimum(v,lim),-lim)
print('w2 col norm after clip %.2f cos %.3f'%(float(vc.norm()),float(vc@v/vc.norm()/v.norm())))
w2[:,j]=vc.float()
print(save_edit(pfx+'w1.weight',w1)); print(save_edit(pfx+'w3.weight',w3)); print(save_edit(pfx+'w2.weight',w2))
np.save('work/gateK.npy',row.astype(np.float32))
cfg=json.load(open('work/edit_current.json')); cfg['copy_unit']=dict(neuron=j,a=A,up=UP,w2norm=W2NORM,q=Q,t=float(t),dir='dK+1.0*rK-%.2f*r6'%GAM); json.dump(cfg,open('work/edit_current.json','w'))
print(cfg)
