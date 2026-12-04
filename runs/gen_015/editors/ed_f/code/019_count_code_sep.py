# Hypothesis: adjacent counts (3|4, 4|5, 5|6) are linearly separable in the residual at readout positions, with a direction shared across probes A/B/D.
import json,numpy as np
D='work/fwd_01/'
meta=json.load(open('work/p1_meta.json'))
def sel(pr,h,par=None): return [i for i,m in enumerate(meta) if m['probe']==pr and m['h']==h and (par is None or m['p']%2==par)]
def dprime(a,b): return (a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2+1e-9)
for L in (13,15,17,19):
    H=np.load(D+f'h{L}.npy').astype(np.float32)
    out=[]
    for (lo,hi) in ((3,4),(4,5),(5,6),(6,7)):
        for src in 'AD':
            v=H[sel(src,hi,0)].mean(0)-H[sel(src,lo,0)].mean(0); nv=np.linalg.norm(v); v/=nv
            row=[]
            for dst in 'ABD':
                par=1 if dst==src else None
                row.append(dprime(H[sel(dst,hi,par)]@v,H[sel(dst,lo,par)]@v))
            # cross-probe cosine of step
            w=H[sel('D' if src=='A' else 'A',hi)].mean(0)-H[sel('D' if src=='A' else 'A',lo)].mean(0)
            out.append('%d|%d %s: n%.1f d\' A %.1f B %.1f D %.1f cos %.2f'%(lo,hi,src,nv,*row,float(w@v/np.linalg.norm(w))))
    print('L%d'%L); [print('   ',o) for o in out]
