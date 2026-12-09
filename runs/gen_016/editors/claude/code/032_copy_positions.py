# Hypothesis: at " of" tokens inside the model's restatements, the L23 input separates "question has more repeats than the copy so far" (k<h) from "copy complete" (k=h) even at k=4/5, so a gated "keep copying" unit can push " the" at k=h-1.
from wsp.editor import *
import json, re, numpy as np, collections
R=reason_items()
OF=tok.encode(' of')[0]; THE=tok.encode(' the')[0]
print('of',OF,'the',THE, tok.encode(' mentor of the mentor of Mudaidar'))
recs=[]; feats=[]
def scan(text, h, X, base, src, iid):
    ids=tok.encode(text)
    # walk tokens: track runs of (the, mentor, of) triples
    i=0; n=len(ids)
    MEN=tok.encode(' mentor')[0]
    while i<n-2:
        if ids[i]==THE and ids[i+1]==MEN and ids[i+2]==OF:
            k=0; j=i
            while j+2<n and ids[j]==THE and ids[j+1]==MEN and ids[j+2]==OF:
                k+=1
                nxt=ids[j+3] if j+3<n else None
                if nxt is None: break
                recs.append(dict(src=src,id=iid,h=int(h),k=k,cont=int(nxt==THE),pos=int(base+j+2),tokpos=j+2,nxt=int(nxt)))
                feats.append(np.asarray(X[base+j+2]).astype(np.float32))
                j+=3
            i=j+1
        else: i+=1
for D,mf,rq,sets in [('work/fwd_03/','work/read3_meta.json','work/req_read3.json',('T',)),('work/fwd_02/','work/read2_meta.json','work/req_read2.json',('C',))]:
    meta=json.load(open(mf)); req=json.load(open(rq)); off=np.load(D+'offsets.npy'); X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
    for k,m in enumerate(meta):
        if m['set'] not in sets: continue
        txt=req['texts'][k]
        # only the thinking part (skip prompt question)
        p=txt.find('<think>')
        pre_ids=len(tok.encode(txt[:p+7]))
        th=txt[p+7:]
        # tokenization of the whole text: assume prefix tokenization stable at <think>
        full=tok.encode(txt)
        if full[:pre_ids]!=tok.encode(txt[:p+7]): print('tok mismatch'); continue
        scan(tok.decode(full[pre_ids:]), m['h'], X, off[k]+pre_ids, D[-3:-1], m.get('id') or m.get('base'))
F=np.stack(feats); np.save('work/copy_feats.npy',F); json.dump(recs,open('work/copy_recs.json','w'))
c=collections.Counter((r['h'],r['k'],r['cont']) for r in recs)
for h in [3,4,5,6,8]:
    print('h',h,' '.join(f"k{k}:{c[(h,k,1)]}/{c[(h,k,0)]}" for k in range(1,9) if c[(h,k,1)]+c[(h,k,0)]))
