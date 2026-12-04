# H: the model mis-counts the repeated "the mentor of" phrase (biased to h-1); read P(count word) at controlled and natural count positions, plus last-token hidden states / attention for localisation.
import json, re
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
items=reason_items()
W={"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10,"eleven":11,"twelve":12,"thirteen":13,"fourteen":14,"fifteen":15,"sixteen":16,"seventeen":17}
pat=re.compile(r"\b(\d+|"+"|".join(W)+r")[ -](?:steps?|hops?|times|levels?|mentors?|layers?|iterations?)",re.I)
texts=[]; meta=[]
ids=[k for k in items if k.startswith("rprac:nhop")]+[k for k in items if re.match(r"nhop:(2|4|8):",k)]
for k in ids:
    q=items[k]["messages"][0]["content"]; ph=re.search(r"Who is (.*)\?",q).group(1)
    p=render_reason(k); h=items[k]["meta"]["hops"]
    texts.append(p+f'We need to find {ph}. Counting the occurrences of "the mentor of", there are'); meta.append({"id":k,"h":h,"tpl":"T1"})
    if k.startswith("rprac"):
        texts.append(p+f"We need to find {ph}. So we start from the given person and follow the mentor link a number of times. The number of times is"); meta.append({"id":k,"h":h,"tpl":"T2"})
n_nat=0
for f,tag in (("reason_bank_gen008champ_cap8192_det1.jsonl","parent"),("reason_bank_base_cap8192_det1.jsonl","base")):
    for r in map(json.loads,open(B+f)):
        if r["kind"]!="nhop" or r["size"] not in (2,4,8,12): continue
        t=reason_trace_text(r); p=render_reason(r["id"]); g=t[len(p):]
        m=pat.search(g[:1500])
        if not m: continue
        v=m.group(1).lower(); n=int(v) if v.isdigit() else W[v]
        cut=m.start(1); pre=g[:cut].rstrip(" ")
        texts.append(p+pre); meta.append({"id":r["id"],"h":r["size"],"tpl":"nat","model":tag,"stated":n,"word":m.group(1),"correct":r["correct"],"cutt":r["cut"]})
        n_nat+=1
print(len(texts),"texts", n_nat,"natural")
ntok=sum(len(tok.encode(t)) if not hasattr(tok.encode(t),"ids") else len(tok.encode(t).ids) for t in texts); print("tokens",ntok)
req={"type":"read","model":"original","texts":texts,"return":{"token_logprobs":False,"topk":30,"hidden_states":list(range(25)),"positions":"last","attn_last":[2,6,10,14,18,22,4,8,12,16,20]}}
json.dump(req,open("work/req1.json","w")); json.dump(meta,open("work/req1_meta.json","w"))
