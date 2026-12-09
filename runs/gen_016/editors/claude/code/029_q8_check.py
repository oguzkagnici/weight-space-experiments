# Hypothesis: Q8_0 rounding of the gate rows (and of the input vector) changes gate pre-activations at count positions by far less than the margins.
from wsp.editor import *
import numpy as np, json
def q8(v):
    v=v.reshape(-1,32); s=np.abs(v).max(1,keepdims=True)/127; s[s==0]=1; return (np.round(v/s)*s).reshape(-1)
w1=load('model.layers.23.feed_forward.w1.weight').numpy()
XC=np.load('work/r2_countpos_L23.npy').astype(np.float32); meta=json.load(open('work/r2_countpos_meta.json')); h=np.array([m['h'] for m in meta])
for j in [5821,2400]:
    r=w1[j].astype(np.float32); rb=r.astype(np.float32)
    g=XC@r; gq=np.array([q8(x)@q8(r) for x in XC])
    print(j,'row norm %.1f'%np.linalg.norm(r),'gate diff q8: mean abs %.3f max %.3f'%(np.abs(g-gq).mean(),np.abs(g-gq).max()), 'fire agree %.3f'%((g>0)==(gq>0)).mean())
