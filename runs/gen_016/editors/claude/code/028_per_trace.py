# Hypothesis: per trace, the first count statement under edit v1 gives "five" for most h5 traces and rarely for h4 traces; quantify first/max P(five), P(six).
from wsp.editor import *
import json, numpy as np, collections, sys
D=sys.argv[1] if len(sys.argv)>1 else 'work/fwd_03/'
meta=json.load(open('work/read3_meta.json')); req=json.load(open('work/req_read3.json'))
off=np.load(D+'offsets.npy'); ti=np.load(D+'topk_ids.npy',mmap_mode='r'); tl=np.load(D+'topk_logprobs.npy',mmap_mode='r')
W={w:tok.encode(' '+w)[0] for w in ['two','three','four','five','six']}
def P(pos,w):
    ids=list(ti[pos]); return float(np.exp(tl[pos][ids.index(W[w])])) if W[w] in ids else 0.0
for h in [3,4,5,6]:
    out=[]
    for k,m in enumerate(meta):
        if m['set']!='T' or m['h']!=h: continue
        ids=tok.encode(req['texts'][k]); a=off[k]
        pos=[i for i in range(len(ids)-1) if ids[i+1] in W.values()]
        if not pos: out.append(None); continue
        f=[(P(a+i,'four'),P(a+i,'five'),P(a+i,'six')) for i in pos]
        out.append((f[0],max(x[1] for x in f),max(x[2] for x in f),len(pos)))
    o=[x for x in out if x]
    print(f'h{h}: traces {len(o)}; first stmt P(four/five/six) mean',np.round(np.mean([x[0] for x in o],0),2),
          '| first P(five)>.5:',sum(x[0][1]>.5 for x in o),'| first P(six)>.5:',sum(x[0][2]>.5 for x in o),
          '| max P(five)>.5:',sum(x[1]>.5 for x in o),'| max P(six)>.5:',sum(x[2]>.5 for x in o))
