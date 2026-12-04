# H (gate before generating): with the L17 keep-copying unit, teacher-forced restatements keep P(" the") high at k=h-1 for h5-h8 while P(stop) at k=h stays high, on pass-2 texts (paired with the original) and on my own fresh clhold puzzles; ordinary trace tokens keep their log-probabilities (paired with pass 4).
import json, re, sys
sys.path.insert(0,"code")
from wsp.editor import *
from importlib import import_module
my=import_module("021_myitems")
r2=json.load(open("work/req2.json")); m2=json.load(open("work/req2_meta.json")); r4=json.load(open("work/req4.json"))
texts=[]; meta=[]
for t,m in zip(r2["texts"],m2):
    if m["v"] in ("A","B"): texts.append(t); meta.append({**m,"src":"p2"})
for it in my.my_items():
    texts.append(it["prompt"]+"We need to find "+" ".join(["the mentor of"]*it["h"])+" "+it["start"]+"."); meta.append({"id":it["id"],"h":it["h"],"v":"A","start":it["start"],"src":"clhold"})
for j,t in enumerate(r4["texts"]): texts.append(t); meta.append({"src":"bg","j":j})
def ids(s):
    e=tok.encode(s); return e.ids if hasattr(e,"ids") else e
print(len(texts), sum(len(ids(t)) for t in texts))
json.dump({"type":"read","model":"edited","texts":texts,"return":{"token_logprobs":True,"topk":5,"positions":"last"}},open("work/req5.json","w")); json.dump(meta,open("work/req5_meta.json","w"))
