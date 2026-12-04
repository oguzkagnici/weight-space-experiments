# H: in generated traces E1 makes question restatements exact (count "mentor of" repeats per restatement), but the model still answers short because it counts/plans the hops separately.
import json, re, collections, sys
from wsp.editor import *
items=reason_items()
cue=re.compile(r"(need|question|asked|phrase|Who is|find|want|compute|\")",re.I)
for p in sys.argv[1:]:
    tab=collections.Counter(); first=collections.Counter()
    for x in map(json.loads,open(p)):
        q=items[x["id"]]["messages"][0]["content"]; s=re.search(r"mentor of (\w+)\?",q).group(1); h=x["size"]
        ks=[]
        for m in re.finditer(r"(?:the )?(?:mentor of (?:the )?)+"+re.escape(s)+r"\b",x["think"]):
            k=len(re.findall("mentor of",m.group(0)))
            if k>=2 and cue.search(x["think"][max(0,m.start()-40):m.start()]): ks.append(k-h)
        for d in ks: tab[d]+=1
        if ks: first[ks[0]]+=1
    print(p,"intended restatements k-h:",dict(sorted(tab.items())),"first:",dict(sorted(first.items())))
