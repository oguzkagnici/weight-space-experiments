# Hypothesis: a mean-difference direction of the L23 MLP input separates "about to self-question" positions (P(?)>.15) from the rest, on held-out traces
from wsp.editor import *
import torch,numpy as np,json
def rankdata(s):
    s=np.asarray(s); o=np.argsort(s,kind='stable'); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1); return r
def roc_auc_score(y,s):
    y=np.asarray(y,bool); r=rankdata(s); n1=y.sum(); n0=(~y).sum(); return (r[y].sum()-n1*(n1+1)/2)/(n1*n0)
D='work/fwd_01/'
meta=json.load(open(D+'meta.json')); mm=json.load(open('work/req1_meta.json'))
nt=meta['n_tokens']; off=np.concatenate([[0],np.cumsum(nt)])
X=np.load(D+'in_model.layers.23.feed_forward.w1.npy',mmap_mode='r')
A=np.load('work/an1_pos.npy'); k=A[:,0].astype(int); g=A[:,2].astype(int); isq=A[:,3]>0; pq=A[:,4]
def fit_text(i):
    name=mm[i][0]
    if ':knk:' in name: return int(name.split(':')[-1])<=3
    if ':nhop:' in name: return (i-21)%3<2
    return False
fit=np.array([fit_text(i) for i in k])
pos=pq>0.15; neg=pq<0.01
Xa=torch.tensor(np.asarray(X[:]).astype(np.float32))
xs=Xa[g]
mp=xs[fit&pos].mean(0); mn=xs[fit&neg].mean(0)
v=mp-mn; print('n pos fit',(fit&pos).sum(),'neg fit',(fit&neg).sum(),'|v|',v.norm().item())
P='model.layers.23.feed_forward.'
p=load(P+'w3.weight').float()[881]/4
vu=v/v.norm()
s=(xs@vu).numpy(); pb=(xs@p).numpy()
for nm,m in (('fit',fit),('held',~fit)):
    print(nm,'AUC pos vs neg %.3f'%roc_auc_score(pos[m&(pos|neg)],s[m&(pos|neg)]),'AUC Q-event vs rest %.3f'%roc_auc_score(isq[m],s[m]),
          'score pos mean %.2f sd %.2f; neg mean %.2f sd %.2f; mid(.01-.15) mean %.2f'%(s[m&pos].mean(),s[m&pos].std(),s[m&neg].mean(),s[m&neg].std(),s[m&~pos&~neg].mean()))
# thresholds on held-out
h=~fit
for th in np.quantile(s[h&neg],[.9,.95,.98,.99,.995]):
    print('thr %.2f: fires on pos %.2f, Q events %.2f, neg %.4f, share of P(?) mass covered %.2f'%(th,(s[h&pos]>th).mean(),(s[h&isq]>th).mean(),(s[h&neg]>th).mean(),pq[h&(s>th)].sum()/pq[h].sum()))
# corr with logit-ish
print('corr(score, log pq) held', np.corrcoef(s[h],np.log(pq[h]+1e-4))[0,1])
# prompt positions and BOS
sall=(Xa@vu).numpy()
think=np.zeros(len(sall),bool); think[g]=True
pr=~think
print('prompt positions: n',pr.sum(),'score mean %.2f max %.2f q99 %.2f'%(sall[pr].mean(),sall[pr].max(),np.quantile(sall[pr],.99)),' BOS scores',sall[off[:5]], 'p.x at BOS',(Xa[off[:3]]@p).numpy())
np.save('work/v_q.npy',v.numpy()); np.save('work/mp.npy',mp.numpy()); np.save('work/mn.npy',mn.numpy())
