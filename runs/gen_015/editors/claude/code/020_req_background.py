# H: the L17 continue direction is specific to copy-decision positions: background positions of ordinary traces (nhop + knk thinking) rarely exceed the threshold. Record the exact L17/L21 MLP inputs at all positions of ~24k tokens of parent traces; token logprobs for a later harm comparison.
import json, re
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
par={r["id"]:r for r in map(json.loads,open(B+"reason_bank_gen008champ_cap8192_det1.jsonl"))}
def ids(s):
    e=tok.encode(s); return e.ids if hasattr(e,"ids") else e
texts=[]; meta=[]
pick=[f"nhop:4:{i}" for i in range(10,20)]+[f"nhop:8:{i}" for i in range(10,14)]+[f"nhop:2:{i}" for i in range(10,12)]+[x for x in par if x.startswith("knk:5:")][4:8]+[x for x in par if x.startswith("knk:7:")][4:8]
for k in pick:
    t=reason_trace_text(par[k]); tt=ids(t)[:1000]
    texts.append(tok.decode(tt)); meta.append({"id":k})
print(len(texts), sum(len(ids(t)) for t in texts))
req={"type":"read","model":"original","texts":texts,"return":{"token_logprobs":True,"positions":"all","inputs":["model.layers.17.feed_forward"]}}
json.dump(req,open("work/req4.json","w")); json.dump(meta,open("work/req4_meta.json","w"))
