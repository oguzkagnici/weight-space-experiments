# Hypothesis: at the A-probe statement position the final logits of number words still rise with the true count (sub-threshold "five"/"six" evidence), i.e. the readout is biased, not blind.
import json,numpy as np,torch
from wsp.editor import *
meta=json.load(open('work/p1_meta.json')); H=np.load('work/fwd_01/h24.npy').astype(np.float32)
E=load_original('model.embed_tokens.weight').float().numpy(); ge=load_original('model.embedding_norm.weight').float().numpy()
words=[' two',' three',' four',' five',' six',' seven',' eight']; ids=[tok(w,add_special_tokens=False).input_ids[0] for w in words]
dig=[tok(str(k),add_special_tokens=False).input_ids[0] for k in range(2,9)]
for pr in 'AD':
    print('probe',pr,'mean final logit (rows h=2..8); cols',words if pr=='A' else '2..8 digits')
    for h in range(2,9):
        idx=[i for i,m in enumerate(meta) if m['probe']==pr and m['h']==h]
        hn=H[idx]; hn=ge*hn/np.sqrt((hn**2).mean(1,keepdims=True)); lg=hn@E[ids if pr=='A' else dig].T
        full=hn@E.T; top=full.max(1)
        print('  h%d'%h,' '.join('%6.1f'%x for x in lg.mean(0)),'| top %.1f'%top.mean())
