# H: finished-wrong answers on 5-6 hop practice chains are one hop short (the (h-1)-th mentor), i.e. the copy error.
import json, re, collections, sys
from wsp.editor import *
items=reason_items()
def pos_tab(path):
    tab=collections.Counter()
    for x in map(json.loads,open(path)):
        it=items[x["id"]]; q=it["messages"][0]["content"]; M=dict(re.findall(r"^(\w+)'s mentor is (\w+)\.",q,re.M)); s=re.search(r"mentor of (\w+)\?",q).group(1); h=x["size"]
        c=[s]
        for _ in range(h+3): c.append(M[c[-1]])
        if x["correct"]: tab[(h,"right")]+=1
        elif x["cut"]: tab[(h,"cut")]+=1
        else:
            p=[i for i,n in enumerate(c) if n==x["pred"]]; tab[(h,"wrong_pos"+",".join(map(str,p)) if p else "wrong_other")]+=1
    return dict(sorted(tab.items()))
for p in sys.argv[1:]: print(p, pos_tab(p))
