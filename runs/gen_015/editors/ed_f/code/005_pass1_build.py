# Hypothesis: the model mis-perceives/mis-translates the number of nested "the mentor of" (undercount); probe count readout for h=1..8.
import json,re
from wsp.editor import *
its=reason_items()
ids=[f'rprac:nhop:{h}:{i}' for i in range(3) for h in (3,4,5,6)]  # 12 puzzles
texts=[];meta=[]
def qline(p):
    m=re.search(r"Who is ((?:the mentor of )+)(\w+)\?",p); return m
for pi,i in enumerate(ids):
    p=render_reason(i); m=qline(p); X=m.group(2)
    for h in range(1,9):
        ph=p[:m.start()]+"Who is "+"the mentor of "*h+X+"?"+p[m.end():]
        nest="the mentor of "*h+X
        A=ph+f"We need to find {nest}. That means we need to go up"
        Bq=ph+f'We need to find {nest}. Let\'s count: in the question, the phrase "the mentor of" appears'
        D=ph+f"We need to find {nest}. Let M1 = mentor of {X}, M2 = mentor of M1, and so on. The answer is M"
        for k,t in (('A',A),('B',Bq),('D',D)):
            texts.append(t); meta.append(dict(p=pi,id=i,h=h,probe=k,X=X))
        if pi<5:
            for j in range(1,h+1):
                texts.append(ph+"We need to find "+("the mentor of "*j).rstrip()); meta.append(dict(p=pi,id=i,h=h,probe='C',j=j,X=X))
n=[len(tok(t,add_special_tokens=False).input_ids) for t in texts]
print(len(texts),sum(n),max(n)); print(texts[0][-400:]); print(repr(texts[3][-120:]))
json.dump(meta,open('work/p1_meta.json','w'))
json.dump({"type":"read","model":"original","texts":texts,"return":{"topk":50,"hidden_states":list(range(25)),"positions":"last","attn_last":[2,4,6,8,10,12,14,16,18,20,22]}},open('work/p1_req.json','w'))
