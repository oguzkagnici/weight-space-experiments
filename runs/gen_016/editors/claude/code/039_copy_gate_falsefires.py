# Hypothesis: the v4 copy gate also fires on non-" of" tokens (e.g. "mentor is" -> " the the"); a suppression direction (mean false-fire positions minus mean " of" copy positions) removes them while keeping copy fires.
from wsp.editor import *
import json, numpy as np, collections
D='work/fwd_03/'; meta=json.load(open('work/read3_meta.json')); req=json.load(open('work/req_read3.json'))
off=np.load(D+'offsets.npy'); X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
gK=np.load('work/edit_v4_gateK.npy') if False else None
import torch
from safetensors.torch import load_file
w1=load_file('work/edit_v4/model.layers.23.feed_forward.w1.weight.safetensors')['tensor'].float()
g=w1[3214].numpy().astype(np.float32); np.save('work/gateK_v4.npy',g)
OF=tok.encode(' of')[0]
fires=collections.Counter(); ofpos=[]; falsepos=[]; tot=0
for k,m in enumerate(meta):
    if m['set'] not in ('T','K','M'): continue
    a,b=off[k],off[k+1]; x=np.asarray(X[a:b]).astype(np.float32); s=x@g
    ids=tok.encode(req['texts'][k]); tot+=len(ids)
    for i in np.where(s>0)[0]:
        cur=ids[i]; fires[tok.decode([cur])]+=1
        (ofpos if cur==OF else falsepos).append(a+i)
print('total tokens',tot,'fires',sum(fires.values()),'top fired current tokens',fires.most_common(15))
F_of=np.asarray(X[sorted(ofpos)]).astype(np.float64); F_false=np.asarray(X[sorted(falsepos)]).astype(np.float64)
sup=F_false.mean(0)-F_of.mean(0); sup/=np.linalg.norm(sup); np.save('work/supK.npy',sup)
print('n of fires',len(ofpos),'n false fires',len(falsepos))
