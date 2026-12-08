# Hypothesis: L23 MLP has near-duplicate neuron pairs (w1 and w3 rows parallel) usable as free slots
from wsp.editor import *
import torch,numpy as np
P='model.layers.23.feed_forward.'
w1=load(P+'w1.weight').float();w3=load(P+'w3.weight').float();w2=load(P+'w2.weight').float()
n1=torch.nn.functional.normalize(w1,dim=1);n3=torch.nn.functional.normalize(w3,dim=1)
c1=n1@n1.T;c3=n3@n3.T
s=torch.minimum(c1.abs(),c3.abs());s.fill_diagonal_(0)
v,i=s.flatten().topk(40)
used={1228,3401,3793,6986,881,5105,331}
for vv,ii in zip(v[::2],i[::2]):
    a,b=divmod(ii.item(),7680)
    print(a,b,'min|cos|=%.3f c1=%.3f c3=%.3f'%(vv,c1[a,b],c3[a,b]),'norm1 %.2f %.2f norm3 %.2f %.2f w2norm %.2f %.2f cosw2 %.3f'%(w1[a].norm(),w1[b].norm(),w3[a].norm(),w3[b].norm(),w2[:,a].norm(),w2[:,b].norm(),torch.cosine_similarity(w2[:,a],w2[:,b],0)),'USED' if a in used or b in used else '')
