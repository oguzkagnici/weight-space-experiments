# Hypothesis: two gated L23 units (slots 5821, 2400, both folded into near-duplicate 331) that read a count direction (A1 h5+h6-2h4 off 30 context PCs) plus a count-word-context term
# make the model say "five" (C5) / "six" (C6) at count-word positions of 5/6-hop chains, and stay silent elsewhere.
from wsp.editor import *
import json, numpy as np, torch, sys
BETA=0.3; A=float(sys.argv[2]) if len(sys.argv)>2 else 10.0; UP=3.0; UP6=float(sys.argv[3]) if len(sys.argv)>3 else 3.0; W2NORM=float(sys.argv[1]) if len(sys.argv)>1 else 4.0; Q5=95; Q6=95
pfx='model.layers.23.feed_forward.'
w1=load_original(pfx+'w1.weight').clone(); w3=load_original(pfx+'w3.weight').clone(); w2=load_original(pfx+'w2.weight').clone()
# --- fold 2400 and 5821 into 331
for j in [2400,5821]:
    al=float(w1[j]@w1[331]/(w1[331]@w1[331])); ga=float(w3[j]@w3[331]/(w3[331]@w3[331]))
    print('fold',j,'alpha %.3f gamma %.3f cos1 %.4f cos3 %.4f'%(al,ga,float(torch.nn.functional.cosine_similarity(w1[j],w1[331],dim=0)),float(torch.nn.functional.cosine_similarity(w3[j],w3[331],dim=0))))
    w2[:,331]+=al*ga*w2[:,j]
# --- directions (float64 numpy)
u=np.load('work/u_count.npy').astype(np.float64); n=np.load('work/nctx.npy').astype(np.float64)
meta=json.load(open('work/r2_countpos_meta.json')); XC=np.load('work/r2_countpos_L23.npy').astype(np.float64)
h=np.array([m['h'] for m in meta])
D='work/fwd_02/'; off=np.load(D+'offsets.npy'); X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
m2=json.load(open('work/read2_meta.json'))
sl=np.concatenate([np.arange(off[k],off[k+1]-(1 if m['set']=='C' else 0)) for k,m in enumerate(m2)])
XB=np.asarray(X[sl[::4]]).astype(np.float64)
p=np.load('work/biasq_k100.npy')
pb=XB@p; print('bias proxy p.x over bg: mean %.3f sd %.3f p1 %.3f p99 %.3f'%(pb.mean(),pb.std(),*np.percentile(pb,[1,99])))
# sink tokens: first 5 tokens of each text
sink=np.concatenate([np.asarray(X[off[k]:off[k]+5]).astype(np.float64) for k in range(len(m2))])
nc=12.35
ratio=(XC@u+BETA*(XC@n))/(XC@p)
t5=np.percentile(ratio[h==4],Q5); t6=np.percentile(ratio[h==5],Q6)
print('theta5 %.3f theta6 %.3f'%(t5,t6))
def gate_row(t):
    g=u+BETA*n-t*p
    return A*g
E=load('model.embed_tokens.weight').double(); gF=load('model.embedding_norm.weight').double(); gP=load(pfx.replace('feed_forward.','post_ffn_norm.weight')).double()
T={w:tok.encode(' '+w)[0] for w in ['four','five','six']}
def out_col(a,b,j):
    v=((E[T[a]]-E[T[b]])*gF*gP); v=v/v.norm()*W2NORM
    # Q8_0 block clip: block = 32 consecutive input columns of a w2 row
    blk=(j//32)*32; others=torch.cat([w2[:,blk:j],w2[:,j+1:blk+32]],1).abs().max(1).values.double()
    lim=0.98*others; vc=torch.maximum(torch.minimum(v,lim),-lim)
    print(f'  col {j} {a}-{b}: norm before {v.norm():.2f} after clip {vc.norm():.2f} cos {float(vc@v/vc.norm()/v.norm()):.3f}')
    return vc.float()
units=[(5821,t5,'five','four',UP),(2400,t6,'six','five',UP6)]
info={}
for j,t,a,b,up in units:
    g=gate_row(t)
    w1[j]=torch.tensor(g,dtype=torch.float32); w3[j]=torch.tensor(up*p,dtype=torch.float32)
    w2[:,j]=out_col(a,b,j)
    # report gate pre-activations
    gc=XC@g; gb=XB@g; gs=sink@g
    print(f' unit {j} ({a}): count-pos fire(>0) '+' '.join(f'h{x}:{(gc[h==x]>0).mean():.2f}' for x in [2,3,4,5,6,8])+f' | bg fire {(gb>0).mean()*1e4:.1f}/10k max {gb.max():.1f} | sink max {gs.max():.1f}')
    info[j]=dict(t=float(t),word=a,against=b)
print(save_edit(pfx+'w1.weight',w1)); print(save_edit(pfx+'w3.weight',w3)); print(save_edit(pfx+'w2.weight',w2))
np.save('work/gate5821.npy',w1[5821].numpy()); np.save('work/gate2400.npy',w1[2400].numpy()); np.save('work/biasp.npy',p)
json.dump(dict(beta=BETA,a=A,up=UP,up6=UP6,w2norm=W2NORM,q5=Q5,q6=Q6,units=info),open('work/edit_current.json','w'))
