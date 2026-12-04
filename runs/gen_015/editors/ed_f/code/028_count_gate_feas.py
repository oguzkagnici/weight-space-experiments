# Hypothesis: at some MLP input (L15-L23) one direction separates count>=5 from count<=4 (and >=4 from <=3) across A/D probe contexts, real statements (R4 vs R8) and background positions, so a gated readout-correction unit is feasible.
import json,numpy as np
D='work/fwd_03/'
meta=json.load(open('work/p3_meta.json'))
L=lambda n: np.load(D+n+'.npy').astype(np.float32)
def sel(kind,hs=None,par=None): return np.array([i for i,m in enumerate(meta) if m['kind']==kind and (hs is None or m['h'] in hs) and (par is None or m.get('p',0)%2==par)])
for lay in (14,15,16,17,20,23):
    X=L(f'in_model.layers.{lay}.feed_forward')
    print('L%d ff input: rms %.3f'%(lay,np.sqrt((X**2).mean())))
    for name,lo,hi in (('3|4',(2,3),(4,5)),('4|5',(3,4),(5,6)),('5|6',(4,5),(6,7))):
        tr=lambda k,hs: X[sel(k,hs,0)].mean(0)
        v=(tr('A',hi)+tr('D',hi))/2-(tr('A',lo)+tr('D',lo))/2; v/=np.linalg.norm(v)
        s=X@v
        f=lambda idx: '%.2f±%.2f'%(s[idx].mean(),s[idx].std()) if len(idx) else 'na'
        b=int(name[0]); 
        print('   %s test: A lo(h=%d) %s hi(h=%d) %s | D lo %s hi %s | R4 %s R8 %s | BG %s max %.2f p95 %.2f'%(name,b,f(sel('A',(b,),1)),b+1,f(sel('A',(b+1,),1)),f(sel('D',(b,),1)),f(sel('D',(b+1,),1)),f(sel('R',(4,))),f(sel('R',(8,))),f(sel('BG')),s[sel('BG')].max(),np.percentile(s[sel('BG')],95)))
