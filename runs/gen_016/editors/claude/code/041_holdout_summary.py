# Summary of the paired hold-out measurement (passes 9 and 10, edit v3) on the 63 rh16 puzzles.
from wsp.editor import *
import json, numpy as np, collections
rows={}
for k in [9,10]:
    for m in ['original','edited']:
        for l in open(f'work/fwd_{k:02d}/gen_{k}_{m}.jsonl'):
            r=json.loads(l); rows.setdefault(r['id'],{})[m]=r
R=reason_items()
ids=sorted(rows); print('n',len(ids))
o=np.array([int(rows[i]['original']['correct']) for i in ids]); e=np.array([int(rows[i]['edited']['correct']) for i in ids])
d=e-o; n=len(d); se=d.std(ddof=1)/np.sqrt(n)*100
print(f'acc orig {o.mean()*100:.1f} edited {e.mean()*100:.1f} diff {d.mean()*100:+.2f} SE {se:.2f} z {d.mean()*100/se:.2f} w->r {(d==1).sum()} r->w {(d==-1).sum()}')
def cap4096(r):  # right within 4096 tokens
    return int(r['correct'] and r['tokens']<=4096)
o4=np.array([cap4096(rows[i]['original']) for i in ids]); e4=np.array([cap4096(rows[i]['edited']) for i in ids])
print(f'at 4096 (from same traces, approx: right and tokens<=4096): orig {o4.mean()*100:.1f} edited {e4.mean()*100:.1f}')
for m in ['original','edited']:
    cut=np.mean([rows[i][m]['cut'] for i in ids])*100; tok=np.mean([rows[i][m]['tokens'] for i in ids]); print(m,'cut %.1f%% mean tokens %.0f'%(cut,tok))
br=[i for i in ids if rows[i]['original']['correct'] and rows[i]['edited']['correct']]
print('both right',len(br),'token diff %.0f'%np.mean([rows[i]['edited']['tokens']-rows[i]['original']['tokens'] for i in br]))
g=collections.defaultdict(lambda:[0,0,0,0,0,0])
for i in ids:
    m=R[i]['meta']; key=f"{m['kind']}{m['size']}"
    g[key][0]+=1; g[key][1]+=rows[i]['original']['correct']; g[key][2]+=rows[i]['edited']['correct']
    g[key][3]+=rows[i]['original']['cut']; g[key][4]+=rows[i]['edited']['cut']
for k_,v in sorted(g.items()): print(f'{k_}: n {v[0]} right {v[1]} -> {v[2]} | cut {v[3]} -> {v[4]}')
