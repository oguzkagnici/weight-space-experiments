# Hypothesis: on fresh 5/6-hop puzzles the parent states an undercount ("four") first and answers with an earlier mentor; table of first count statement, pred position in chain.
import json,re,collections,sys
from wsp.editor import *
f=sys.argv[1]; its=reason_items()
rows=[json.loads(l) for l in open(f)]
for r in rows:
    if 'nhop' not in r['id']: 
        print(r['id'],'R' if r['correct'] else ('X' if r['cut'] else 'W'),r['tokens']); continue
    it=its[r['id']]; q=it['messages'][-1]['content']; m=dict(re.findall(r"(\w+)'s mentor is (\w+)\.",q)); start=re.search(r"of (\w+)\?",q).group(1)
    chain=[start]
    for i in range(10): chain.append(m[chain[-1]])
    h=it['meta']['hops']; k=[i for i,c in enumerate(chain[:h+3]) if c==r['pred']] if r.get('pred') else None
    t=r['think']; ms=[mm.group(1) for mm in re.finditer(r"\b(one|two|three|four|five|six|seven|eight|\d)[- ](steps?|levels?|times)\b",t)]
    cyc=len(set(chain[:h+1]))<h+1
    print(r['id'],'R' if r['correct'] else ('X' if r['cut'] else 'W'),r['tokens'],'pred@',k,'cycle' if cyc else '','first counts',ms[:6],'| n',dict(collections.Counter(ms).most_common(4)))
