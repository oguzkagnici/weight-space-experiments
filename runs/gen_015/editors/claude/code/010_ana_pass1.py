# H: P(correct count word) falls with h and errors are biased short (h-1); test at template positions T1/T2 and natural count positions.
import json, numpy as np, collections
from wsp.editor import *
D="work/fwd_01/"; meta=json.load(open("work/req1_meta.json"))
I=np.load(D+"topk_ids.npy"); V=np.load(D+"topk_logprobs.npy")
words=["one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen"]
def tid(s):
    e=tok.encode(s); e=e.ids if hasattr(e,"ids") else e; return e[0] if len(e)==1 else None
W={tid(" "+w):i+1 for i,w in enumerate(words)}; W.update({tid(" "+w.capitalize()):i+1 for i,w in enumerate(words)})
W.pop(None,None)
res=collections.defaultdict(list)
for j,m in enumerate(meta):
    if m["tpl"]=="nat" and m["stated"]<2: continue
    p=collections.defaultdict(float)
    for t,lp in zip(I[j],V[j]):
        if int(t) in W: p[W[int(t)]]+=float(np.exp(lp))
    tot=sum(p.values())
    if tot<0.05: res[(m["tpl"],m["h"],"no-number")].append(1); continue
    am=max(p,key=p.get)
    res[(m["tpl"],m["h"],"P(correct)")].append(p.get(m["h"],0)/tot)
    res[(m["tpl"],m["h"],"argmax-h")].append(am-m["h"])
    res[(m["tpl"],m["h"],"Pnum")].append(tot)
for k in sorted(res):
    v=res[k]
    if k[2]=="argmax-h": print(k, dict(collections.Counter(v)))
    elif k[2]=="no-number": print(k,len(v))
    else: print(k, round(float(np.mean(v)),3), "n",len(v))
