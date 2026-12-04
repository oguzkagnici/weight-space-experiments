# Hypothesis: gate z = v.x - T*(p.x) (p = mean-input bias proxy) fires at draft-end breaks and near-equivalent "answer just stated" breaks only; choose T on train texts, check on test texts.
import json,numpy as np
D='work/fwd_02/'
X=np.asarray(np.load(D+'in_model.layers.23.feed_forward.npy',mmap_mode='r'),dtype=np.float32)
lab=np.load('work/p2_lab.npy'); txt=np.load('work/p2_txt.npy'); strs=json.load(open('work/p2_strs.json'))
tr=(txt%2==0); te=~tr
dirs=np.load('work/p2_dirs.npy'); u=lambda v: v/np.linalg.norm(v)
v=u(u(dirs[0])+u(dirs[1])+u(dirs[2]))
mu=X[tr].mean(0); p=mu/(mu@mu)
s=X@v; b=X@p
for T in (8,10,11,12,14,16,18,20):
    z=s-T*b
    out=[]
    for nm,m in (('train',tr),('test',te)):
        zc=z[(lab==1)&m]; zo=z[(lab!=1)&m]
        out.append('%s commit: mean %.2f p10 %.2f min %.2f frac>0 %.2f | others: max %.2f n>0 %d (of %d) n>1 %d'%(nm,zc.mean(),np.percentile(zc,10),zc.min(),(zc>0).mean(),zo.max(),(zo>0).sum(),len(zo),(zo>1).sum()))
    print('T',T,' || '.join(out))
T=16; z=s-T*b
idx=np.argsort(-np.where(lab==1,-99,z))[:40]
print('top non-commit z at T=%d'%T)
for g in idx: print('  z %.2f s %.1f b %.2f lab%d txt%d %r <- %r'%(z[g],s[g],b[g],lab[g],txt[g],strs[g],''.join(strs[max(g-14,0):g])[-56:]))
print('lowest commits:')
ci=np.where(lab==1)[0]; 
for g in ci[np.argsort(z[ci])[:8]]: print('  z %.2f s %.1f b %.2f txt%d %r <- %r'%(z[g],s[g],b[g],txt[g],strs[g],''.join(strs[max(g-14,0):g])[-56:]))
np.save('work/gate_v.npy',v); np.save('work/gate_p.npy',p)
