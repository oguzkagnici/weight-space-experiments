# H: the hop-count error is a COPYING error: when the model restates "the mentor of ... of X" it drops (or adds) a repetition; count repetitions in every restatement of the question phrase.
import json, re, collections
from wsp.editor import *
B="/home/user/weight-space-experiments/runs/shared/"
items=reason_items()
for tag,f in (("parent","reason_bank_gen008champ_cap8192_det1.jsonl"),("base","reason_bank_base_cap8192_det1.jsonl")):
    tab=collections.defaultdict(collections.Counter); first=collections.defaultdict(collections.Counter)
    for r in map(json.loads,open(B+f)):
        if r["kind"]!="nhop": continue
        txt=items[r["id"]]["messages"][0]["content"]; start=re.search(r"mentor of (\w+)\?",txt).group(1); h=r["size"]
        reps=[len(re.findall(r"mentor of",m.group(0))) for m in re.finditer(r"(?:mentor of (?:the )?)+"+re.escape(start)+r"\b",r["think"])]
        reps=[k for k in reps if k>=2 or h==2]   # restatements of the phrase (k>=2 avoids 'mentor of X' single steps)
        out="R" if r["correct"] else ("C" if r["cut"] else "W")
        for i,k in enumerate(reps):
            d=k-h; tab[h]["d%+d"%d]+=1
        if reps: first[(h,out)]["first d%+d"%(reps[0]-h)]+=1; first[(h,out)]["any_short"]+=any(k<h for k in reps)
        first[(h,out)]["n"]+=1
    for h in sorted(tab): print(tag,"h",h,"all restatements:",dict(tab[h]))
    for k in sorted(first): print(tag,k,dict(first[k]))
