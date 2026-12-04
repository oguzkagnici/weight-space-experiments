# Hypothesis: the A-context "count>=4 vs 3" direction at the L23 MLP input fires in 4-hop traces around count statements and not in 2-hop or knk traces (pass-2 all-position data), with a mean-direction bias proxy as threshold.
import json,numpy as np,collections
D3='work/fwd_03/'; D2='work/fwd_02/'
meta=json.load(open('work/p3_meta.json')); m2=json.load(open('work/p2_meta.json'))
X3=np.load(D3+'in_model.layers.23.feed_forward.npy').astype(np.float32)
X2=np.asarray(np.load(D2+'in_model.layers.23.feed_forward.npy',mmap_mode='r'),dtype=np.float32)
lab=np.load('work/p2_lab.npy'); txt=np.load('work/p2_txt.npy'); strs=json.load(open('work/p2_strs.json'))
def sel(kind,hs=None): return np.array([i for i,m in enumerate(meta) if m['kind']==kind and (hs is None or m['h'] in hs)])
v=X3[sel('A',(4,))].mean(0)-X3[sel('A',(3,))].mean(0); v/=np.linalg.norm(v)
p=np.load('work/gate_p.npy')
s3=X3@v; b3=X3@p; s2=X2@v; b2=X2@p
print('bias proxy at A %.2f D %.2f R %.2f BG %.2f'%(b3[sel('A')].mean(),b3[sel('D')].mean(),b3[sel('R')].mean(),b3[sel('BG')].mean()))
size=np.array([m['size'] for m in m2])[txt]; kind=np.array([m['kind']=='nhop' for m in m2])[txt]
for T in (0,1,2,3):
    z3=s3-T*b3; z2=s2-T*b2
    row=' '.join('A%d %.2f'%(h,z3[sel('A',(h,))].mean()) for h in range(2,8))+' | '+' '.join('D%d %.2f'%(h,z3[sel('D',(h,))].mean()) for h in range(2,8))
    r4=z3[sel('R',(4,))]; r8=z3[sel('R',(8,))]; bg=z3[sel('BG')]
    print('T',T,row,'| R4 %.2f±%.2f min %.2f R8 %.2f±%.2f | BG %.2f±%.2f max %.2f'%(r4.mean(),r4.std(),r4.min(),r8.mean(),r8.std(),bg.mean(),bg.std(),bg.max()))
    th=lab!=3
    for nm,mask in (('nhop2',kind&(size==2)&th),('nhop4',kind&(size==4)&th),('knk',(~kind)&th),('prompt',lab==3)):
        zz=z2[mask]; print('    pass2 %s: n %d frac>0.5 %.4f frac>1 %.4f max %.2f'%(nm,len(zz),(zz>0.5).mean(),(zz>1).mean(),zz.max()))
T=1; z2=s2-T*b2
for nm,mask in (('nhop4',kind&(size==4)&(lab!=3)),('nhop2',kind&(size==2)&(lab!=3)),('knk',(~kind)&(lab!=3)),('prompt',lab==3)):
    idx=np.where(mask)[0]; top=idx[np.argsort(-z2[idx])[:14]]
    print('top in',nm)
    for g in top: print('   z %.2f txt%d %r <- %r'%(z2[g],txt[g],strs[g],''.join(strs[max(g-16,0):g])[-70:]))
# next-token of high positions in nhop4: what follows
idx=np.where(kind&(size==4)&(lab!=3)&(z2>0.8))[0]
print('nhop4 z>0.8: n',len(idx),'next tokens',collections.Counter(strs[g+1] for g in idx).most_common(25))
np.save('work/c4_v.npy',v)
