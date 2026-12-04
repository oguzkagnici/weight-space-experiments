# H: restatements meant as the whole question (after "need/question/asked/phrase/Who is" or in quotes) are often short; these, not deliberate sub-chains, carry the count error.
import json, re, collections
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
items=reason_items()
cue=re.compile(r"(need|question|asked|phrase|Who is|find|want|compute|\"|“)",re.I)
for tag,f in (("parent","reason_bank_gen008champ_cap8192_det1.jsonl"),("base","reason_bank_base_cap8192_det1.jsonl")):
    tab=collections.defaultdict(collections.Counter)
    for r in map(json.loads,open(B+f)):
        if r["kind"]!="nhop" or r["size"] not in (4,8): continue
        txt=items[r["id"]]["messages"][0]["content"]; start=re.search(r"mentor of (\w+)\?",txt).group(1); h=r["size"]
        out="R" if r["correct"] else ("C" if r["cut"] else "W")
        n_full=0; n_short=0; first_short=None
        for m in re.finditer(r"(?:the )?(?:mentor of (?:the )?)+"+re.escape(start)+r"\b",r["think"]):
            k=len(re.findall("mentor of",m.group(0)))
            pre=r["think"][max(0,m.start()-40):m.start()]
            if k<2 or not cue.search(pre): continue
            if k==h: n_full+=1
            elif k<h:
                n_short+=1
                if first_short is None: first_short=m.start()/len(r["think"])
        tab[(h,out)]["traces"]+=1; tab[(h,out)]["with_short"]+=n_short>0; tab[(h,out)]["short"]+=n_short; tab[(h,out)]["full"]+=n_full
    for k in sorted(tab): print(tag,k,dict(tab[k]))
