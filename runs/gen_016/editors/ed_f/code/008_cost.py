# Hypothesis: sentences ending in "?" plus the doubt sentences that follow take a large share of K&K thinking
from wsp.editor import *
import json,re,numpy as np,random
B='/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl'
rows=[json.loads(l) for l in open(B)]
it=reason_items()
random.seed(0)
for kind in ('knk','nhop'):
    sh=[];ex=[]
    for r in rows:
        if it[r['id']]['meta']['kind']!=kind: continue
        t=r['think']
        sents=re.split(r'(?<=[.?!:])\s+',t)
        tot=sum(len(s) for s in sents); q=0;a=0;run=0
        for i,s in enumerate(sents):
            if s.endswith('?') or s.endswith('?"') or s.endswith('?)'):
                q+=len(s)
                j=i+1
                # following doubt sentences: until a sentence starting with So/Thus/Now/Therefore/Hence/Then or list item
                while j<len(sents) and j<i+6 and not re.match(r'(So|Thus|Now|Therefore|Hence|Then|Next|- |\d+\.|\(\d)',sents[j]) and not sents[j].endswith('?'):
                    a+=len(sents[j]); j+=1
                if random.random()<0.004: ex.append(' | '.join(sents[max(0,i-1):j+1])[:420])
        sh.append((q/tot,a/tot))
    sh=np.array(sh);print(kind,'share of chars: ?-sentences %.3f, following until resolution %.3f'%tuple(sh.mean(0)))
    for e in ex[:7]: print('   EX:',e.encode('ascii','replace').decode().replace('\n',' '))
