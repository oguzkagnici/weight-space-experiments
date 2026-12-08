# Hypothesis: (A) the residual at a count statement ("we need to go up") carries a usable 5-vs-4 / 6-vs-5 hop signal somewhere
# in layers 10-23, and (B,D) the stated count / walk step causally controls whether the model continues walking past step 4.
from wsp.editor import *
import json, re, random
R=reason_items()
random.seed(0)
def facts_of(i):
    txt=render_reason(i)
    return txt, dict(re.findall(r"([A-Z][a-z]+)'s mentor is ([A-Z][a-z]+)\.", txt))
qre=re.compile(r'Who is ((?:the mentor of )+)([A-Z][a-z]+)\?')
def with_h(txt,h):
    m=qre.search(txt); X=m.group(2)
    return txt[:m.start()]+'Who is '+'the mentor of '*h+X+'?'+txt[m.end():], X
texts=[]; meta=[]
rs=[i for i in R if i.startswith('rs15:nhop:')]; rs.sort()
rp=[i for i in R if i.startswith('rp16:nhop:')]; rp.sort()
# Set A: count probes, phrasing 1, 32 bases x h 3..7
bases=random.sample(rs,32)
for b in bases:
    txt,_=facts_of(b)
    for h in [3,4,5,6,7]:
        t,X=with_h(txt,h)
        texts.append(t+'We need to find the '+'mentor of the '*(h-1)+'mentor of '+X+'. That means we need to go up')
        meta.append(dict(set='A1',base=b,h=h))
# Set A2: phrasing 2, 16 bases x h 4,5,6
for b in bases[:16]:
    txt,_=facts_of(b)
    for h in [4,5,6]:
        t,X=with_h(txt,h)
        texts.append(t+'The question asks: "Who is the '+'mentor of the '*(h-1)+'mentor of '+X+'?" So the number of steps is')
        meta.append(dict(set='A2',base=b,h=h))
# chains
def chain(i):
    txt,F=facts_of(i); m=qre.search(txt); h=m.group(1).count('mentor'); c=[m.group(2)]
    for _ in range(h): c.append(F[c[-1]])
    return txt,c,h
def walk(c,k):
    return ''.join(f"Step {j}: {c[j-1]}'s mentor is {c[j]}.\n" for j in range(1,k+1))
# Set D: walk decision after step 4 (no count statement), rp16 h4,5,6 x 16
for h in [4,5,6]:
    ids=[i for i in rp if i.startswith(f'rp16:nhop:{h}:')][:16]
    for i in ids:
        txt,c,hh=chain(i); assert hh==h
        texts.append(txt+'We need to find the '+'mentor of the '*(h-1)+'mentor of '+c[0]+'.\n\n'+walk(c,4))
        meta.append(dict(set='D',base=i,h=h,next=c[5] if h>4 else None))
# Set B: forced count word, rs15 h5,h6 x 10, words four/five/six, after step 4
for h in [5,6]:
    ids=[i for i in rs if i.startswith(f'rs15:nhop:{h}:')][:10]
    for i in ids:
        txt,c,hh=chain(i); assert hh==h
        for w in ['four','five','six']:
            texts.append(txt+'We need to find the '+'mentor of the '*(h-1)+'mentor of '+c[0]+'. That means we need to go up '+w+' levels.\n\n'+walk(c,4))
            meta.append(dict(set='B',base=i,h=h,word=w))
n=[len(tok.encode(t)) for t in texts]
print(len(texts), sum(n), max(n))
for s in ['A1','A2','D','B']:
    j=[k for k,m in enumerate(meta) if m['set']==s][0]; print(s, repr(texts[j][-260:]))
req={"type":"read","model":"original","texts":texts,"return":{"topk":50,"hidden_states":list(range(0,25)),
     "inputs":["model.layers.%d.feed_forward.w1"%l for l in [14,17,20,22,23]],"positions":"last","attn_last":[10,14,18]}}
json.dump(req,open('work/req_read1.json','w')); json.dump(meta,open('work/read1_meta.json','w'))
