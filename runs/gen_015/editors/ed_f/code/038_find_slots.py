# Hypothesis: L23 has further near-duplicate neuron pairs (w1,w3,w2 cos > .995) besides the known groups, usable as free slots.
from wsp.editor import *
import torch
P='model.layers.23.feed_forward.'
w1,w3,w2=[load_original(P+k+'.weight').float() for k in ('w1','w3','w2')]
a=torch.nn.functional.normalize(w2.T,dim=1)
used={1228,3401,3793,6986,331,881,5105}
best=[]
for s in range(0,7680,960):
    c=a[s:s+960]@a.T
    for i in range(c.shape[0]): c[i,s+i]=0
    v,j=c.max(1)
    for i in range(c.shape[0]):
        if v[i]>0.99: best.append((float(v[i]),s+i,int(j[i])))
seen=set()
for v,i,j in sorted(best,reverse=True):
    if (j,i) in seen or i in used or j in used: continue
    seen.add((i,j))
    c1=float(torch.nn.functional.cosine_similarity(w1[i],w1[j],dim=0)); c3=float(torch.nn.functional.cosine_similarity(w3[i],w3[j],dim=0))
    print(i,j,'w2 cos %.4f w1 %.4f w3 %.4f norms w1 %.3f/%.3f w3 %.3f/%.3f w2 %.3f/%.3f'%(v,c1,c3,w1[i].norm(),w1[j].norm(),w3[i].norm(),w3[j].norm(),w2[:,i].norm(),w2[:,j].norm()))
