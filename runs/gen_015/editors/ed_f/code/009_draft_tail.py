# Hypothesis: traces write the final-format answer inside <think> (draft) and then keep going; measure tail after first exact-format draft.
import json,re,collections
from wsp.editor import *
B='/home/user/weight-space-experiments/runs/shared/reason_bank_%s_cap8192_det1.jsonl'
its=reason_items()
def drafts(r):
    t=r['think']; meta=its[r['id']]['meta']; out=[]
    if r['kind']=='knk':
        names=meta['names']
        pat=r"\n".join(r"\(%d\) %s is a (knight|knave)\.?"%(i+1,re.escape(n)) for i,n in enumerate(names))
        for m in re.finditer(pat,t):
            out.append((m.end(),[g=='knight' for g in m.groups()]==meta['solution'], t[max(0,m.start()-14):m.start()].strip()[-11:]))
    else:
        for m in re.finditer(r"[Tt]he answer is \"?\*{0,2}(\w+)",t):
            if m.group(1) in meta['people']: out.append((m.end(),m.group(1)==meta['gold'],''))
    return out
for name in ['gen008champ','base']:
  rows=[json.loads(l) for l in open(B%name)]
  print('=====',name)
  for kind,sizes in (('knk',(3,5,7)),('nhop',(2,4,8,12,16))):
    for n in sizes:
        rr=[r for r in rows if r['kind']==kind and r['size']==n]
        fin=[r for r in rr if not r['cut']]; cut=[r for r in rr if r['cut']]
        fd=[(r,drafts(r)) for r in fin]; cd=[(r,drafts(r)) for r in cut]
        fw=[(r,d) for r,d in fd if d]; cw=[(r,d) for r,d in cd if d]
        tail=[(1-d[0][0]/len(r['think']))*r['tokens'] for r,d in fw]
        print(kind,n,'fin',len(fin),'w/draft',len(fw),'first right',sum(d[0][1] for r,d in fw),'final right',sum(r['correct'] for r,d in fw),'mean #drafts',round(sum(len(d) for r,d in fw)/max(1,len(fw)),1),'tail tok mean',round(sum(tail)/max(1,len(tail))),
              '| cut',len(cut),'w/draft',len(cw),'first right',sum(d[0][1] for r,d in cw),'tokpos',[round(d[0][0]/len(r['think'])*8192) for r,d in cw])
        if name=='gen008champ' and kind=='knk': print('    preceded by:',collections.Counter(d[0][2] for r,d in fw+cw).most_common(5))
