# Hypothesis: L23 near-duplicate neurons {331,5105,881},{5821,2400} are still free slots in the parent (check cosines & norms).
from wsp.editor import *
import torch
P='model.layers.23.feed_forward.'
w1,w3,w2=[load_original(P+k+'.weight').float() for k in ('w1','w3','w2')]
print(w1.shape,w2.shape,[n for n in NAMES if 'layers.23' in n])
def cs(a,b): return float(torch.nn.functional.cosine_similarity(a,b,dim=0))
for g in ([331,5105,881],[5821,2400]):
    for i in g:
        for j in g:
            if i<j: print(i,j,'w1',round(cs(w1[i],w1[j]),4),'w3',round(cs(w3[i],w3[j]),4),'w2',round(cs(w2[:,i],w2[:,j]),4),'norms w2',round(float(w2[:,i].norm()),3),round(float(w2[:,j].norm()),3),'w1',round(float(w1[i].norm()),3),round(float(w1[j].norm()),3),'w3',round(float(w3[i].norm()),3),round(float(w3[j].norm()),3))
print('median norms w1,w3,w2col',float(w1.norm(dim=1).median()),float(w3.norm(dim=1).median()),float(w2.norm(dim=0).median()))
for n in ['model.layers.23.ffn_norm.weight','model.layers.23.post_ffn_norm.weight','model.embedding_norm.weight']:
    g=load_original(n).float(); print(n,g.shape,float(g.mean()),float(g.std()),float(g.min()),float(g.max()))
print(tok.convert_tokens_to_ids(['</think>','<think>','<|im_end|>']))
