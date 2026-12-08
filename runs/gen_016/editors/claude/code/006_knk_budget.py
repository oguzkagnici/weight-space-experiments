# Hypothesis: in cut 6-7-person K&K traces the budget goes to re-deriving / re-checking settled roles and restarting case splits; count markers per trace.
from wsp.editor import *
import json, re, collections, numpy as np
R=reason_items()
B=[json.loads(l) for l in open('/home/user/weight-space-experiments/runs/shared/reason_bank_gen015champ_rs15_cap8192_det1.jsonl')]
marks=['Wait','Actually','Let\'s re','Let\'s double','double-check','verify','Case','case','Assume','assume','Suppose','contradiction','Contradiction','consistent','Thus','So ']
rows=[]
for r in B:
    m=R[r['id']]['meta']
    if m['kind']!='knk': continue
    t=r['think']; L=len(t)
    d={'id':r['id'],'n':m['size'],'cut':r['cut'],'tok':r['tokens'],'chars':L}
    for k in marks: d[k]=t.count(k)/max(1,L)*1000
    # first position where all names are assigned correctly in a short window (proxy for having the solution)
    names=m['names']; sol=m['solution']
    rows.append(d)
import pandas as pd
df=pd.DataFrame(rows)
pd.set_option('display.width',250)
print(df.groupby(["n","cut"]).size()); print(df.groupby(['n','cut'])[['tok','chars']+marks].mean().round(2).T)
