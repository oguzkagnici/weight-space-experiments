# helper: reconstruct the exact MLP input (ffn_norm output) of layer L at recorded positions from h_{L+1} and the recorded feed_forward output
import numpy as np, torch
from wsp.editor import load
def rms_norm(x,w,eps=1e-6): return w*x/np.sqrt((x*x).mean(-1,keepdims=True)+eps)
def ffn_input(D,L):
    h=np.load(D+f"h{L+1}.npy"); y=np.load(D+f"out_model.layers.{L}.feed_forward.npy")
    gpost=load(f"model.layers.{L}.post_ffn_norm.weight").float().numpy(); gffn=load(f"model.layers.{L}.ffn_norm.weight").float().numpy()
    xmid=h-rms_norm(y,gpost)
    return rms_norm(xmid,gffn), xmid, y
