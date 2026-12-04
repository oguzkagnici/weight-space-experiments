# H: at the copy decision point the residual stream separates "more repeats to copy" (k<h) from "end of the source phrase" (k=h) better than the output does at k=h-1; record states/heads/MLP outputs at decision points for a read-out (DLA) and a mean-difference gate.
import json, re
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
items=reason_items()
par={r["id"]:r for r in map(json.loads,open(B+"reason_bank_gen008champ_cap8192_det1.jsonl"))}
def ids(s):
    e=tok.encode(s); return e.ids if hasattr(e,"ids") else e
texts=[]; meta=[]
def add(k,pre,h,kk,v):
    q=items[k]["messages"][0]["content"]; start=re.search(r"mentor of (\w+)\?",q).group(1)
    texts.append(pre+" ".join(["the mentor of"]*kk)); meta.append({"id":k,"h":h,"k":kk,"v":v,"start":start,"start_tok":ids(" "+start)[0]})
for k in [k for k in items if k.startswith("rprac:nhop")]:
    h=items[k]["meta"]["hops"]
    for kk in (h-2,h-1,h): add(k,render_reason(k)+"We need to find ",h,kk,"A")
for k in [k for k in items if re.match(r"nhop:(4|8|12):",k)]:
    h=items[k]["meta"]["hops"]
    for kk in (h-1,h): add(k,render_reason(k)+"We need to find ",h,kk,"A")
for k in [k for k in items if re.match(r"nhop:(4|8):\d$",k)]:
    h=items[k]["meta"]["hops"]; p=render_reason(k)
    g=reason_trace_text(par[k])[len(p):][:1500]; g=g[:g.rfind("\n")]
    for kk in (h-1,h): add(k,p+g+"\n\nLet me restate what we need: ",h,kk,"B")
print(len(texts), sum(len(ids(t)) for t in texts))
HL=list(range(0,25,2))+[23,24]
req={"type":"read","model":"original","texts":texts,"return":{"topk":20,"positions":"last","hidden_states":sorted(set(HL)),
     "inputs":[f"model.layers.{l}.self_attn.o_proj" for l in (2,4,6,8,10,12,14,16,18,20,22)],
     "outputs":[f"model.layers.{l}.self_attn.o_proj" for l in (2,4,6,8,10,12,14,16,18,20,22)]+[f"model.layers.{l}.feed_forward" for l in range(10,24)]}}
json.dump(req,open("work/req3.json","w")); json.dump(meta,open("work/req3_meta.json","w"))
