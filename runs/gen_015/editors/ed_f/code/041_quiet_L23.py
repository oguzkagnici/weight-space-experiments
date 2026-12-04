# Hypothesis: some L23 MLP neurons are quiet on puzzle traces (max |activation| x column norm tiny over 295 recorded positions) and can host a new unit at negligible cost.
import json,numpy as np
from wsp.editor import *
A=np.load('work/fwd_03/mlp23.npy').astype(np.float32); print(A.shape)
w2=load_original('model.layers.23.feed_forward.w2.weight').float().numpy(); cn=np.linalg.norm(w2,axis=0)
score=np.abs(A).max(0)*cn; order=np.argsort(score)
print('overall: median max|a|*norm %.3f'%np.median(score))
for j in order[:12]: print(j,'max|a| %.4f mean|a| %.4f colnorm %.3f score %.4f'%(np.abs(A[:,j]).max(),np.abs(A[:,j]).mean(),cn[j],score[j]))
print('2400/5821:',[(j,float(np.abs(A[:,j]).max()),float(cn[j])) for j in (2400,5821,331,881,5105)])
