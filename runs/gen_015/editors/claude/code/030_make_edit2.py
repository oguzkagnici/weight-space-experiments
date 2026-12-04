# H: repurposing the two quietest L17 MLP neurons (in different Q8 blocks; same gate, each writes the clipped column, so the write doubles) as the gated "keep copying" unit (gate = paired continue score + 0.75 x context score - threshold via bias proxy; up = bias proxy; down = residual continue-minus-stop direction at h18, clipped to the Q8 block absmax) raises P(" the") at k=h-1 copy decisions without touching k=h stops.
import json, numpy as np, torch, sys
from wsp.editor import *
L=17; STRENGTH=float(sys.argv[1]) if len(sys.argv)>1 else 1.0; ALPHA=1.0
meta=json.load(open("work/req3_meta.json")); h=np.array([m["h"] for m in meta]); k=np.array([m["k"] for m in meta]); ids=np.array([m["id"]+m["v"] for m in meta])
X=np.load("work/p3_ffnin_L17.npy").astype(np.float64); Xb=np.load("work/fwd_04/in_model.layers.17.feed_forward.npy").astype(np.float64)
gate=np.load("work/gate_w_bgmean.npy")                       # w - Tabs * p  (pre-activation = gate . x)
p=np.load("work/unit_p.npy"); p=p/(X@p).mean()              # up row: p.x ~ 1 at decisions
W1=load_original(f"model.layers.{L}.feed_forward.w1.weight").float().numpy(); W3=load_original(f"model.layers.{L}.feed_forward.w3.weight").float().numpy(); W2=load_original(f"model.layers.{L}.feed_forward.w2.weight").float().numpy()
# quietest neuron on background
def silu(z): return z/(1+np.exp(-z))
tot=np.zeros(W1.shape[0])
for i in range(0,len(Xb),2000):
    xb=Xb[i:i+2000]; tot+=np.abs(silu(xb@W1.T)*(xb@W3.T)).sum(0)
imp=tot/len(Xb)*np.linalg.norm(W2,axis=0)
order=np.argsort(imp); n=int(order[0]); n2=int([j for j in order[1:] if j//32!=n//32][0]); print("quietest neurons",n,n2,"mean |act|*|w2| %.2e %.2e (median neuron %.2e)"%(imp[n],imp[n2],np.median(imp)))
# write direction: paired h18 difference (k=h-1 minus k=h)
H18=np.load("work/fwd_03/h18.npy").astype(np.float64)
diffs=[H18[np.where((ids==u)&(k==h-1))[0][0]]-H18[np.where((ids==u)&(k==h))[0][0]] for u in set(ids[h<=8]) if ((ids==u)&(k==h-1)).sum() and ((ids==u)&(k==h)).sum()]
D18=np.mean(diffs,0); u=D18/np.linalg.norm(D18); print("|paired h18 diff| %.2f, |h18| %.1f"%(np.linalg.norm(D18),np.linalg.norm(H18,axis=1).mean()))
g_post=load_original(f"model.layers.{L}.post_ffn_norm.weight").float().numpy()
Y=np.load(f"work/fwd_03/out_model.layers.{L}.feed_forward.npy").astype(np.float64); ry=np.sqrt((Y**2).mean(1)).mean()
a_h6=np.mean([silu(ALPHA*z) for z in X[(h==6)&(k==5)]@gate])
target=STRENGTH*np.linalg.norm(D18)        # residual shift at the median h6 k=h-1 firing
col=target/a_h6*(u/g_post)*ry
# Q8 block clipping on w2 rows
def clip(nn):
    blk=(nn//32)*32; others=np.delete(W2[:,blk:blk+32],nn-blk,axis=1); lim=0.98*np.abs(others).max(1); return np.clip(col,-lim,lim),(np.abs(col)>lim).mean()
colA,clipped=clip(n); colB,_=clip(n2); col=colA
print("a(h6,k-1) %.2f; w2 col norm %.2f; clipped entries %.1f%%"%(a_h6,np.linalg.norm(col),100*clipped))
# realised residual shift at decision points (post_ffn_norm renormalises the whole MLP output)
act=silu(ALPHA*(X@gate))*(X@p); colsum=colA+colB
def shift(i):
    y0=Y[i]; y1=y0+act[i]*colsum
    n0=g_post*y0/np.sqrt((y0**2).mean()+1e-6); n1=g_post*y1/np.sqrt((y1**2).mean()+1e-6); return (n1-n0)@u
for H in (4,5,6,8):
    print(f"  h{H}: shift along u at k-1 {np.mean([shift(i) for i in np.where((h==H)&(k==H-1))[0]]):+.2f}  at k {np.mean([shift(i) for i in np.where((h==H)&(k==H))[0]]):+.2f}  (|paired diff| {np.linalg.norm(D18):.2f})")
w1=W1.copy(); w3=W3.copy(); w2=W2.copy()
w1[n]=ALPHA*gate; w3[n]=p; w2[:,n]=colA; w1[n2]=ALPHA*gate; w3[n2]=p; w2[:,n2]=colB
for name,arr in ((f"model.layers.{L}.feed_forward.w1.weight",w1),(f"model.layers.{L}.feed_forward.w3.weight",w3),(f"model.layers.{L}.feed_forward.w2.weight",w2)):
    print(save_edit(name,torch.tensor(arr,dtype=torch.float32)))
json.dump({"layer":L,"neurons":[n,n2],"strength":STRENGTH,"alpha":ALPHA,"beta":0.75},open("work/edit_spec.json","w"))
