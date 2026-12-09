# Hypothesis check for edit v1: P(five) at h5 / P(six) at h6 count positions rise on held-out probes and later bank count statements; h3/h4 unchanged; gates silent on background.
from wsp.editor import *
import json, numpy as np, collections, sys
D=sys.argv[1] if len(sys.argv)>1 else 'work/fwd_03/'
meta=json.load(open('work/read3_meta.json')); req=json.load(open('work/req_read3.json'))
off=np.load(D+'offsets.npy'); X=np.load('work/fwd_03/in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
ti=np.load(D+'topk_ids.npy',mmap_mode='r'); tl=np.load(D+'topk_logprobs.npy',mmap_mode='r')
g5=np.load('work/gate5821.npy'); g6=np.load('work/gate2400.npy')
W={w:tok.encode(' '+w)[0] for w in ['two','three','four','five','six']}
def P(pos,w):
    ids=list(ti[pos]); return float(np.exp(tl[pos][ids.index(W[w])])) if W[w] in ids else 0.0
res=collections.defaultdict(list)
for k,m in enumerate(meta):
    if m['set'].startswith('P'):
        p=off[k+1]-1; x=np.asarray(X[p]).astype(np.float32)
        res[(m['set'],m['h'])].append([P(p,w) for w in W]+[float(x@g5),float(x@g6)])
print('probe sets: mean P(two three four five six) | mean gate5 gate6 | frac g5>0 g6>0')
for key in sorted(res):
    a=np.array(res[key]); print(key, np.round(a[:,:5].mean(0),3), np.round(a[:,5:].mean(0),1), np.round((a[:,5:]>0).mean(0),2))
# bank traces: positions whose actual next token is a number word
rows=collections.defaultdict(list); fires=collections.Counter(); ctx=[]
for k,m in enumerate(meta):
    if m['set'] not in ('T','K','M'): continue
    a,b=off[k],off[k+1]; x=np.asarray(X[a:b]).astype(np.float32); G5=x@g5; G6=x@g6
    ids=tok.encode(req['texts'][k])
    lab=m['set']+(str(m['h']) if m['set']=='T' else '')
    fires[lab+'_tok']+=b-a; fires[lab+'_g5']+=int((G5>0).sum()); fires[lab+'_g6']+=int((G6>0).sum())
    for i in range(len(ids)-1):
        nxt=ids[i+1]
        if m['set']=='T' and nxt in W.values():
            rows[m['h']].append([P(a+i,w) for w in W]+[G5[i]>0,G6[i]>0])
        if (G5[i]>0 or G6[i]>0) and len(ctx)<40:
            ctx.append((lab,round(float(G5[i]),1),round(float(G6[i]),1),tok.decode(ids[max(0,i-10):i+1])[-60:],tok.decode(ids[i+1:i+3])))
print('bank traces, positions before a written number word: mean P(two three four five six) | frac g5>0 g6>0')
for h in sorted(rows):
    a=np.array(rows[h],dtype=float); print(' h',h,'n',len(a),np.round(a[:,:5].mean(0),3),np.round(a[:,5:].mean(0),2))
print(dict(fires))
for c in ctx: print(' fire',c[0],c[1],c[2],repr(c[3]),'->',repr(c[4]))
