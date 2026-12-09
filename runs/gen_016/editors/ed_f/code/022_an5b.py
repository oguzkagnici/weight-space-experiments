# Hypothesis: a direction for (non-draft) solution-list-end breaks vs PRE-solution positions has a clean margin (leave-one-text-out); post-solution high scorers are benign
from wsp.editor import *
import json,numpy as np,torch,sys
D='work/fwd_05/'
meta=json.load(open(D+'meta.json')); mm=json.load(open('work/req5_meta.json')); req=json.load(open('work/req5.json'))
nt=meta['n_tokens']; off=np.concatenate([[0],np.cumsum(nt)])
X=torch.tensor(np.load(D+'in_model.layers.23.feed_forward.w1.npy').astype(np.float32))
lab=np.load('work/an5_lab.npy'); N=len(X)
txt=np.zeros(N,int); pre=np.zeros(N,bool)
for k in range(len(nt)):
    txt[off[k]:off[k+1]]=k
    oks=[tj for tj,brk,ok,dr in mm[k]['marks'] if ok]
    first=min(oks)-8*mm[k]['size']-10   # start of first correct list (approx: list spans ~8 tokens per person)
    pre[off[k]:off[k]+max(first,0)]=True
pre&=(lab>=0)
P='model.layers.23.feed_forward.'
w3=load_original(P+'w3.weight').float(); p=w3[881]/4
px=(X@p).numpy()
pos=(lab==2)
print('pre-solution tokens',pre.sum(),'pre breaks',(pre&(lab==1)).sum(),'pos',pos.sum())
def direction(fit):
    mp=X[torch.tensor(fit&pos)].mean(0); v=torch.zeros(2048)
    for neg in (pre&(lab==1),pre):
        dd=mp-X[torch.tensor(fit&neg)].mean(0); v+=dd/dd.norm()
    return v
s=np.zeros(N)
for k in range(len(nt)):
    v=direction(txt!=k); m=txt==k; s[m]=(X[torch.tensor(m)]@v).numpy()
np.save('work/an5_s2.npy',s)
for name,m in (('pos nondraft',pos),('draft',lab==3),('bad-list',lab==4),('pre breaks',pre&(lab==1)),('pre all',pre),('post other',(~pre)&(lab>=0)&(lab<2)),('prompt',lab==-1)):
    print('%-12s n %6d mean %6.2f min %6.2f q10 %6.2f q50 %6.2f q99 %6.2f max %6.2f | p.x mean %.2f'%(name,m.sum(),s[m].mean(),s[m].min(),np.quantile(s[m],.1),np.median(s[m]),np.quantile(s[m],.99),s[m].max(),px[m].mean()))
premax=np.sort(s[pre])[-10:]; print('top pre scores',np.round(premax,1))
for th in (premax[-1],premax[-1]+2,premax[-1]+4):
    print('thr %.1f: nondraft pos fire %.2f, draft %.2f, post-other positions firing %d'%(th,(s[pos]>th).mean(),(s[lab==3]>th).mean(),(s[(~pre)&(lab>=0)&(lab<2)]>th).sum()))
for g in np.argsort(-s*pre)[:5]:
    k=txt[g]; ids=tok(req['texts'][k],add_special_tokens=False).input_ids; j=g-off[k]
    print('PRE %.1f'%s[g],mm[k]['id'],j,'of',nt[k],repr(tok.decode(ids[max(0,j-40):j+1]))[-200:].encode('ascii','replace').decode(),'=>',repr(tok.decode(ids[j+1:j+7])))
# positives that score low
for g in np.where(pos)[0][np.argsort(s[pos])[:5]]:
    k=txt[g]; ids=tok(req['texts'][k],add_special_tokens=False).input_ids; j=g-off[k]
    print('LOWPOS %.1f'%s[g],mm[k]['id'],repr(tok.decode(ids[max(0,j-40):j+1]))[-200:].encode('ascii','replace').decode(),'=>',repr(tok.decode(ids[j+1:j+7])))
v=direction(np.ones(N,bool)); np.save('work/v_L.npy',v.numpy())
