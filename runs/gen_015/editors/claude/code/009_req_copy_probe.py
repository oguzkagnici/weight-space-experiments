# H: hop-count errors are premature stops when copying the repeated phrase "the mentor of"; at each " of" of a teacher-forced restatement read P(" the") (continue) vs P(start name) (stop); truncated texts at the k=h-1 and k=h decision points give attention for localisation.
import json, re
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
items=reason_items()
par={r["id"]:r for r in map(json.loads,open(B+"reason_bank_gen008champ_cap8192_det1.jsonl"))}
def ids(s):
    e=tok.encode(s); return e.ids if hasattr(e,"ids") else e
texts=[]; meta=[]
nh=[k for k in items if k.startswith("rprac:nhop")]+[k for k in items if re.match(r"nhop:\d+:",k)]
for k in nh:
    q=items[k]["messages"][0]["content"]; start=re.search(r"mentor of (\w+)\?",q).group(1); h=items[k]["meta"]["hops"]
    p=render_reason(k); phrase=" ".join(["the mentor of"]*h)+" "+start
    # A: first restatement right after <think>
    texts.append(p+"We need to find "+phrase+"."); meta.append({"id":k,"h":h,"v":"A","start":start})
    # B: restatement after the parent's own trace prefix (bank items only; 3000 chars of natural thinking)
    if k in par and re.match(r"nhop:(4|8):(1?[0-9])$",k) and int(k.split(":")[2])<20:
        g=reason_trace_text(par[k])[len(p):][:2000]
        g=g[:g.rfind("\n")] if "\n" in g else g
        texts.append(p+g+"\n\nLet me restate what we need: "+phrase+"."); meta.append({"id":k,"h":h,"v":"B","start":start})
# decision-point texts (attention, hidden states at the last token) on rprac: end at the (h-1)-th and h-th " of"
for k in [k for k in nh if k.startswith("rprac")]:
    q=items[k]["messages"][0]["content"]; start=re.search(r"mentor of (\w+)\?",q).group(1); h=items[k]["meta"]["hops"]; p=render_reason(k)
    for kk in (h-1,h):
        texts.append(p+"We need to find "+" ".join(["the mentor of"]*kk)); meta.append({"id":k,"h":h,"v":"D","k":kk,"start":start,"start_tok":ids(" "+start)[0],"the_tok":ids(" the")[0]})
print(len(texts), sum(len(ids(t)) for t in texts))
req={"type":"read","model":"original","texts":texts,"return":{"token_logprobs":True,"topk":20,"positions":"all","attn_last":[2,4,6,8,10,12,14,16,18,20,22]}}
json.dump(req,open("work/req2.json","w")); json.dump(meta,open("work/req2_meta.json","w"))
