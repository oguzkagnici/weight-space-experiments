# Hypothesis: if the new L23 unit dominates the MLP output at a fire position, the post_ffn_norm caps the logit push; estimate that cap for five-four with recorded final residual norms (one matrix product, read-out only).
from wsp.editor import *
import numpy as np, json
E=load('model.embed_tokens.weight'); gF=load('model.embedding_norm.weight'); gP=load('model.layers.23.post_ffn_norm.weight')
T={w:tok.encode(' '+w)[0] for w in ['three','four','five','six']}
h24=np.load('work/fwd_01/h24.npy').astype(np.float32); h23=np.load('work/fwd_01/h23.npy').astype(np.float32)
rms=np.sqrt((h24**2).mean(1)); print('rms(h24) at probes', np.percentile(rms,[5,50,95]).round(2))
d=h24-h23; print('|h24-h23| ', np.percentile(np.linalg.norm(d,axis=1),[5,50,95]).round(2))
for a,b in [('five','four'),('six','five')]:
    v=(E[T[a]]-E[T[b]])*gF*gP; w=v/np.sqrt((v**2).mean())   # rms-normalised write
    y=gP*w                                                      # post_ffn_norm output if the unit dominates
    dl=float(((E[T[a]]-E[T[b]])*gF)@y)/np.median(rms)
    print(a,'-',b,'max push (logits) ~ %.1f'%dl, '| |y| %.1f'%float(y.norm()))
    # side effect on other number words
    for w_ in T: print('   ',w_, round(float((E[T[w_]]*gF)@y)/float(np.median(rms)),2))
