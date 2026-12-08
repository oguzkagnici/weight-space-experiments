# Hypothesis: other layers also hold near-duplicate MLP neuron pairs (w1 and w3 rows nearly parallel) usable as free slots.
from wsp.editor import *
import torch, json
res={}
for l in range(10,24):
    w1=load(f'model.layers.{l}.feed_forward.w1.weight'); w3=load(f'model.layers.{l}.feed_forward.w3.weight')
    a=w1/w1.norm(dim=1,keepdim=True); b=w3/w3.norm(dim=1,keepdim=True)
    best=[]
    for c0 in range(0,7680,1024):
        s1=a[c0:c0+1024]@a.T; s3=b[c0:c0+1024]@b.T
        s=torch.minimum(s1,s3)
        for i in range(s.shape[0]): s[i,c0+i]=-1
        v,j=s.max(1)
        for i in range(s.shape[0]):
            if v[i]>0.98 and c0+i<j[i]: best.append((c0+i,int(j[i]),round(float(v[i]),4)))
    res[l]=best; print(l, best[:10])
json.dump(res,open('work/dup_pairs.json','w'))
