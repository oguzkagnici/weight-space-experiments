# Hypothesis: using w3 as a second detector (five-ness absent) confines the four-over-three push of unit C4 to count=4 states: activation = silu(6(v34.x - p.x)) * c*(th5*p.x - v45.x).
import json,numpy as np
meta3=json.load(open('work/p3_meta.json')); X3=np.load('work/fwd_03/in_model.layers.23.feed_forward.npy').astype(np.float32)
X2=np.asarray(np.load('work/fwd_02/in_model.layers.23.feed_forward.npy',mmap_mode='r'),dtype=np.float32)
def sel(kind,hs=None,said=None): return np.array([i for i,m in enumerate(meta3) if m['kind']==kind and (hs is None or m['h'] in hs) and (said is None or m.get('said') in said)])
p=np.load('work/gate_p.npy'); v4=np.load('work/c4_v.npy'); xb=X2[0]
v45=X3[sel('A',(5,))].mean(0)-X3[sel('A',(4,))].mean(0); v45/=np.linalg.norm(v45); np.save('work/c45_v.npy',v45)
print('cos(v34,v45) %.2f'%(v4@v45))
silu=lambda z: z/(1+np.exp(-np.clip(z,-60,60)))
offbos=lambda v: v-(v@xb)/(xb@xb)*xb
row=offbos(6*(v4-p))
for th5,c in ((1.9,0.33),(1.5,0.4),(2.4,0.27)):
    w3=c*(th5*p-v45)
    a=lambda X: silu(X@row)*(X@w3)
    f=lambda idx: '%.2f'%a(X3[idx]).mean()
    B=a(X2)
    print('th5 %.1f | A h2-7 %s | D %s | R4 said-three %s±%.2f said-four %s | R8 %s | BG mean %.3f min %.2f max %.2f | pass2 p1 %.2f p99 %.2f min %.2f max %.2f mean %.4f'%(th5,' '.join(f(sel('A',(h,))) for h in range(2,8)),' '.join(f(sel('D',(h,))) for h in range(2,8)),f(sel('R',(4,),('three',))),a(X3[sel('R',(4,),('three',))]).std(),f(sel('R',(4,),('four','4'))),f(sel('R',(8,))),a(X3[sel('BG')]).mean(),a(X3[sel('BG')]).min(),a(X3[sel('BG')]).max(),np.percentile(B,1),np.percentile(B,99),B.min(),B.max(),B.mean()))
