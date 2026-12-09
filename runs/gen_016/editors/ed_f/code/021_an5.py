# Hypothesis: list-end breaks separate from all other positions (leave-one-text-out) with a margin that allows a safe threshold
from wsp.editor import *
import json,numpy as np,torch
from collections import Counter
D='work/fwd_05/'
meta=json.load(open(D+'meta.json')); mm=json.load(open('work/req5_meta.json')); req=json.load(open('work/req5.json'))
nt=meta['n_tokens']; off=np.concatenate([[0],np.cumsum(nt)])
X=torch.tensor(np.load(D+'in_model.layers.23.feed_forward.w1.npy').astype(np.float32))
ti=np.load(D+'topk_ids.npy'); tv=np.load(D+'topk_logprobs.npy')
EOT=tok.convert_tokens_to_ids('</think>'); print('</think> id',EOT)
dec={}
def d(i):
    if i not in dec: dec[i]=tok.decode([int(i)])
    return dec[i]
lab=np.zeros(len(X),int)  # 0 other token, 1 other break, 2 ok-list break (non-draft), 3 draft ok break, 4 bad-list break, -1 prompt
txt=np.zeros(len(X),int)
for k,text in enumerate(req['texts']):
    ids=tok(text,add_special_tokens=False).input_ids; assert len(ids)==nt[k]
    strs=[d(i) for i in ids]; th=max(j for j,s in enumerate(strs) if '<think>' in s)
    txt[off[k]:off[k+1]]=k
    lab[off[k]:off[k]+th+1]=-1
    for j in range(th+1,len(ids)):
        if '\n\n' in strs[j]: lab[off[k]+j]=1
    for tj,brk,ok,dr in mm[k]['marks']:
        if brk is None: continue
        lab[off[k]+brk]=(3 if dr else 2) if ok else 4
print(Counter(lab.tolist()))
pth=np.array([float(np.exp(tv[g][ti[g]==EOT]).sum()) for g in range(len(X))])
for L in (2,3,4,1):
    m=lab==L
    nx=Counter(d(ti[g][0]) for g in np.where(m)[0])
    print('label',L,'n',m.sum(),'P(</think>) mean %.4f max %.3f'%(pth[m].mean(),pth[m].max()),'top1 next:',nx.most_common(10))
P='model.layers.23.feed_forward.'
w1=load_original(P+'w1.weight').float(); w3=load_original(P+'w3.weight').float(); p=w3[881]/4
print('S-unit preact at labels: ', {L: (round(float((X[lab==L]@w1[881]).mean()),1), round(float((X[lab==L]@w1[881]).max()),1)) for L in (2,3,4,1,0)})
pos=(lab==2)|(lab==3)
def direction(mask_fit):
    mp=X[mask_fit&pos].mean(0)
    v=torch.zeros(2048)
    for neg in ((lab==1),(lab>=0)&~pos):
        dd=mp-X[mask_fit&neg].mean(0); v+=dd/dd.norm()
    return v
# leave-one-text-out
s=np.zeros(len(X))
for k in range(len(nt)):
    v=direction(torch.tensor(txt!=k)); m=txt==k
    s[m]=(X[m]@v).numpy()/ (X[m]@p).numpy().clip(0.3)   # ratio to bias proxy
    
for L in (2,3,4,1,0,-1):
    m=lab==L
    if m.sum(): print('LOTO score/p label',L,'n',m.sum(),'mean %.2f min %.2f q10 %.2f | q99 %.2f q999 %.2f max %.2f'%(s[m].mean(),s[m].min(),np.quantile(s[m],.1),np.quantile(s[m],.99),np.quantile(s[m],.999),s[m].max()))
negmax=np.sort(s[(lab==0)|(lab==1)])[-15:]; print('top neg scores',np.round(negmax,2))
for th in (negmax[-1],negmax[-5],negmax[-15]):
    print('thr %.2f: pos nondraft fire %.2f, draft fire %.2f, bad-list fire %s'%(th,(s[lab==2]>th).mean(),(s[lab==3]>th).mean(),(s[lab==4]>th).tolist()))
# show top negatives context
order=np.argsort(-s*((lab==0)|(lab==1)))[:8]
for g in order:
    k=txt[g]; ids=tok(req['texts'][k],add_special_tokens=False).input_ids; j=g-off[k]
    print('NEG %.2f'%s[g],mm[k]['id'],repr(tok.decode(ids[max(0,j-45):j+1]))[-230:].encode('ascii','replace').decode(),'=>',repr(tok.decode(ids[j+1:j+8])))
v=direction(torch.ones(len(X),dtype=torch.bool)); np.save('work/v_L.npy',v.numpy())
np.save('work/an5_lab.npy',lab); np.save('work/an5_s.npy',s)
