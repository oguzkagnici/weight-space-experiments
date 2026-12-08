# Hypothesis: the parent's C4 unit (L23 n5105) gives a template (gate/up/down norms, read-out direction) for count-word units.
from wsp.editor import *
import torch
w1=load('model.layers.23.feed_forward.w1.weight'); w3=load('model.layers.23.feed_forward.w3.weight'); w2=load('model.layers.23.feed_forward.w2.weight')
b1=load_base('model.layers.23.feed_forward.w1.weight')
E=load('model.embed_tokens.weight')
g=load('model.embedding_norm.weight'); pf=load('model.layers.23.post_ffn_norm.weight')
for n in [881,5105,5821,2400,331,1000]:
    print(n, 'w1',round(float(w1[n].norm()),3),'w3',round(float(w3[n].norm()),3),'w2',round(float(w2[:,n].norm()),3), 'w2 absmax',round(float(w2[:,n].abs().max()),4))
ids={w:tok.encode(' '+w)[0] for w in ['three','four','five','six']}
c=w2[:,5105]
for w,i in ids.items(): print(w, 'w2col . (E*g*pf)', round(float((c*pf*g)@E[i]),3))
print('typical w2 abs per row-block max', float(w2.abs().max()), float(w2.abs().mean()))
print('post_ffn_norm gain stats', float(pf.mean()), float(pf.abs().max()), 'final norm', float(g.mean()))
print('cos(w1[5105], w1[5821])', float(torch.nn.functional.cosine_similarity(w1[5105],w1[5821],dim=0)))
