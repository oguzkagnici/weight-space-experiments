# Hypothesis: an A-context-only direction (statement "go up N steps") separates count 5/6 from 4 with background positions below threshold.
import json,numpy as np
D='work/fwd_03/'
meta=json.load(open('work/p3_meta.json'))
L=lambda n: np.load(D+n+'.npy').astype(np.float32)
def sel(kind,hs=None,par=None): return np.array([i for i,m in enumerate(meta) if m['kind']==kind and (hs is None or m['h'] in hs) and (par is None or m.get('p',0)%2==par)])
for lay in (15,16,17,20,23):
    X=L(f'in_model.layers.{lay}.feed_forward')
    for name,lo,hi in (('3|4',(3,),(4,)),('4|5',(4,),(5,)),('5|6',(5,),(6,))):
        v=X[sel('A',hi,0)].mean(0)-X[sel('A',lo,0)].mean(0); v/=np.linalg.norm(v); s=X@v
        f=lambda idx: '%.2f±%.2f'%(s[idx].mean(),s[idx].std())
        b=int(name[0]); bg=s[sel('BG')]
        allA=' '.join('%.2f'%s[sel('A',(h,),1)].mean() for h in range(2,8)); allD=' '.join('%.2f'%s[sel('D',(h,))].mean() for h in range(2,8))
        r4=s[sel('R',(4,))]; said=np.array([meta[i]['said'] for i in sel('R',(4,))])
        print('L%d %s | A h2-7: %s | D: %s | R4 said-three %.2f said-four %.2f, R8 %s | BG %s max %.2f p90 %.2f'%(lay,name,allA,allD,r4[said=='three'].mean(),r4[np.isin(said,['four','4'])].mean(),f(sel('R',(8,))),f(sel('BG')),bg.max(),np.percentile(bg,90)))
