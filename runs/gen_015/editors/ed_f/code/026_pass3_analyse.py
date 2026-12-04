# Hypothesis: the count code written at layer 14 comes mostly from a few attention heads (H0,H15,H12,H14: mass on the question's repeated phrase); attribute the h15-h14 count step to heads / MLP14 and compare real statements and background.
import json,numpy as np,collections,torch
from wsp.editor import *
D='work/fwd_03/'
meta=json.load(open('work/p3_meta.json')); M=json.load(open(D+'meta.json')); print(list(M['files'].keys()))
ti=np.load(D+'topk_ids.npy'); tl=np.load(D+'topk_logprobs.npy')
L=lambda n: np.load(D+n+'.npy').astype(np.float32)
def sel(kind,h=None): return np.array([i for i,m in enumerate(meta) if m['kind']==kind and (h is None or m['h']==h)])
words=['one','two','three','four','five','six','seven','eight','nine','ten']
num={}
for k,w in enumerate(words):
    for s in (' '+w,w,' '+str(k+1),str(k+1)):
        ids=tok(s,add_special_tokens=False).input_ids
        if len(ids)==1: num[ids[0]]=k+1
def numdist(i):
    p=np.zeros(11)
    for a,b in zip(ti[i],tl[i]):
        if int(a) in num: p[num[int(a)]]+=np.exp(b)
    return p
print('replication on 10 new puzzles: mean P by number, rows h=2..7')
for kind in 'AD':
    for h in range(2,8):
        P=np.array([numdist(i) for i in sel(kind,h)]); 
        print(' ',kind,h,' '.join('%d:%.2f'%(n,P[:,n].mean()) for n in range(1,9) if P[:,n].mean()>0.01))
print('real first count statements: said vs model distribution at that point')
for h in (4,8):
    c=collections.Counter()
    for i in sel('R',h):
        P=numdist(i); c[(meta[i]['said'],int(P.argmax()) if P.sum()>0.2 else None)]+=1
    print(' ',h,dict(c))
h14,h15,h16=L('h14'),L('h15'),L('h16')
pool=lambda h: np.concatenate([sel('A',h),sel('D',h)])
u=h15[pool(6)].mean(0)-h15[pool(3)].mean(0); un=np.linalg.norm(u); u/=un
print('count axis u at h15 (6 minus 3): norm %.2f'%un)
for nm,H in (('h14',h14),('h15',h15),('h16',h16)):
    print(' ',nm,'proj on u by h (A | D):',' '.join('%.2f'%(H[sel('A',h)]@u).mean() for h in range(2,8)),'|',' '.join('%.2f'%(H[sel('D',h)]@u).mean() for h in range(2,8)), '| sd within %.2f'%np.mean([(H[sel('A',h)]@u).std() for h in range(2,8)]))
bg=sel('BG'); R4=sel('R',4); R8=sel('R',8)
print('  h15 proj: background mean %.2f sd %.2f min %.2f max %.2f | R4 mean %.2f sd %.2f | R8 mean %.2f sd %.2f'%((h15[bg]@u).mean(),(h15[bg]@u).std(),(h15[bg]@u).min(),(h15[bg]@u).max(),(h15[R4]@u).mean(),(h15[R4]@u).std(),(h15[R8]@u).mean(),(h15[R8]@u).std()))
# attribution of layer-14 write: attention heads (o_proj input) and MLP14
Z=L('in_model.layers.14.self_attn.o_proj'); Wo=load_original('model.layers.14.self_attn.o_proj.weight').float().numpy()
gop=load_original('model.layers.14.post_operator_norm.weight').float().numpy()
attn_out=L('out_model.layers.14.self_attn')
tot=Z@Wo.T; print('check o_proj recon vs recorded attn out: corr %.3f'%np.corrcoef(tot.ravel()[:200000],attn_out.ravel()[:200000])[0,1], 'rms tot %.3f'%np.sqrt((tot**2).mean()))
rms=np.sqrt((tot**2).mean(1,keepdims=True))
print('per-head contribution to u (after post_operator_norm: g*head_out/rms_total), mean by h; A then D')
contrib=np.zeros((16,len(meta)))
for hd in range(16):
    out=Z[:,hd*128:(hd+1)*128]@Wo[:,hd*128:(hd+1)*128].T
    contrib[hd]=((gop*out/rms)@u)
for kind in 'AD':
    print(' probe',kind)
    for hd in range(16):
        row=[contrib[hd][sel(kind,h)].mean() for h in range(2,8)]
        if abs(row[4]-row[1])>0.03: print('   H%2d'%hd,' '.join('%+.2f'%x for x in row),'  (6 minus 3: %+.2f)'%(row[4]-row[1]))
    row=[contrib.sum(0)[sel(kind,h)].mean() for h in range(2,8)]; print('   all heads',' '.join('%+.2f'%x for x in row),'  (6 minus 3: %+.2f)'%(row[4]-row[1]))
    d=(h15-h14)@u; row=[d[sel(kind,h)].mean() for h in range(2,8)]; print('   h15-h14  ',' '.join('%+.2f'%x for x in row),'  (6 minus 3: %+.2f)'%(row[4]-row[1]))
np.save('work/count_u15.npy',u); np.save('work/count_contrib.npy',contrib)
print('rms of L23 ff output (pre post-norm): all %.4f'%np.sqrt((L('out_model.layers.23.feed_forward')**2).mean()), 'per-pos rms p10/p50/p90', np.percentile(np.sqrt((L('out_model.layers.23.feed_forward')**2).mean(1)),[10,50,90]))
print('rms h24 p10/50/90',np.percentile(np.sqrt((L('h24')**2).mean(1)),[10,50,90]))
