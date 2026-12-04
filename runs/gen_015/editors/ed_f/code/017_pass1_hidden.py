# Hypothesis: the count is a (compressive) number-line in the residual at the readout position; logit lens by layer + step geometry.
import json,numpy as np,collections,torch
from wsp.editor import *
D='work/fwd_01/'
meta=json.load(open('work/p1_meta.json'))
E=load_original('model.embed_tokens.weight').float(); g=load_original('model.embedding_norm.weight').float()
words=['one','two','three','four','five','six','seven','eight','nine']
for pr,pre in (('A',' '),('B',' '),('D','')):
    idx=[i for i,m in enumerate(meta) if m['probe']==pr]; hs=np.array([meta[i]['h'] for i in idx])
    if pr=='D': ids=[tok(str(k+1),add_special_tokens=False).input_ids[0] for k in range(9)]
    else: ids=[tok(' '+w,add_special_tokens=False).input_ids[0] for w in words]
    En=E[ids]
    print('probe',pr,'lens argmax number by layer (rows: layer; cols h=1..8: mean lens-argmax)')
    for L in (8,10,12,14,16,18,20,21,22,23,24):
        H=torch.tensor(np.load(D+f'h{L}.npy')[idx].astype(np.float32))
        Hn=H/H.pow(2).mean(1,keepdim=True).sqrt()*g
        lg=Hn@En.T; am=lg.argmax(1).numpy()+1
        row=[am[hs==h].mean() for h in range(1,9)]
        # geometry
        M=torch.stack([H[torch.tensor(hs==h)].mean(0) for h in range(1,9)])
        d=M[1:]-M[:-1]; cs=[float(torch.nn.functional.cosine_similarity(d[i],d[i+1],dim=0)) for i in range(6)]
        print('  L%2d'%L,' '.join('%.1f'%x for x in row),'| step norms',' '.join('%.1f'%float(x.norm()) for x in d),'| cos consecutive',' '.join('%.2f'%c for c in cs),'| rms %.2f'%float(H.pow(2).mean().sqrt()))
