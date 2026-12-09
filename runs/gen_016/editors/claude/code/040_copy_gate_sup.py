# Hypothesis: gate = dK + rK - r6 - delta*sup keeps the copy fires (h5k4, h6k4/5) and removes most non-" of" fires measured on pass-3 positions.
from wsp.editor import *
import json, numpy as np
Fc=np.load('work/copy_feats.npy').astype(np.float64); recs=json.load(open('work/copy_recs.json'))
h=np.array([r['h'] for r in recs]); k=np.array([r['k'] for r in recs])
sel=(k>=4)&(k<=5)&(h>=4)&(h<=6); y=h>k
q=np.load('work/biasq_k100.npy'); base=np.load('work/dK.npy')+np.load('work/rK.npy')-np.load('work/r6.npy'); sup=np.load('work/supK.npy')
D='work/fwd_03/'; meta=json.load(open('work/read3_meta.json')); req=json.load(open('work/req_read3.json'))
off=np.load(D+'offsets.npy'); X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
OF=tok.encode(' of')[0]
# held-out-ish: use the second half of T/K/M texts for evaluation of false fires (sup was built on all; report both halves)
idx=[k_ for k_,m in enumerate(meta) if m['set'] in ('T','K','M')]
Xs=[];isof=[];half=[]
for n_,k_ in enumerate(idx):
    a,b=off[k_],off[k_+1]; Xs.append(np.asarray(X[a:b:2]).astype(np.float32)); ids=np.array(tok.encode(req['texts'][k_]))[::2]; isof.append(ids==OF); half.append(np.full(len(ids),n_%2))
Xs=np.concatenate(Xs); isof=np.concatenate(isof); half=np.concatenate(half)
for dl in [0,1,2,3]:
    g=base-dl*sup; r=(Fc@g)/(Fc@q); t=np.percentile(r[sel&~y],90)
    s=(Xs@g)/(Xs@q)-t
    fk=lambda hh,kk:(r[(h==hh)&(k==kk)]>t).mean()
    print(f'delta {dl} t {t:.2f}: h4k4 {fk(4,4):.2f} h5k4 {fk(5,4):.2f} h5k5 {fk(5,5):.2f} h6k4 {fk(6,4):.2f} h6k5 {fk(6,5):.2f} h6k6 {fk(6,6):.2f} | non-of fires per 10k tokens: {(s[~isof]>0).mean()*1e4:.1f} | of-token fires {(s[isof]>0).mean()*100:.1f}%')
g=base; r=(Fc@g)/(Fc@q); t=np.percentile(r[sel&~y],90); s=(Xs@g)/(Xs@q)-t
cont=np.array([rr['cont'] for rr in recs])
ws=sel&y&(cont==0)
print('margin (ratio units) at wrong stops k4/5: pct 25/50/75', np.round(np.percentile(r[ws]-t,[25,50,75]),2), 'frac>0', round(float((r[ws]>t).mean()),2))
print('margin at non-of false fires (>0): pct 50/90/max', np.round(np.percentile(s[(~isof)&(s>0)],[50,90,100]),2))
print('margin at of false-ish fires in pass3 (>0): pct 50/90', np.round(np.percentile(s[isof&(s>0)],[50,90]),2))
