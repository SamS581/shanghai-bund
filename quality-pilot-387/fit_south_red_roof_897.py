"""Source-training manual clerestory line controls measured across 5
views; view 269 reserved. Reject the right corner as an exact measurement
because reserved error is large; use only approximate width from outline."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
d=Path('quality-pilot-387/south-red-facade-864');p=d/'native-895';M={int(q['key'].split('-')[1]):q for q in json.load(open(p/'manifest-private.json'))['sources']};r=json.load(open(d/'manual-865-public.json'));C=np.array(r['lowerWindowPlaneCenterXZ']);E=np.array(r['eastNormalXZ']);T=np.array(r['alongAxisXZ'])
tracks={'clerestoryLeft':{218:[492,315],230:[489,313],241:[484,314],251:[487,316],260:[485,319],269:[498,325]},'clerestoryRight':{218:[708,310],230:[708,312],241:[693,315],251:[685,318],260:[679,323],269:[654,329]}}
def proj(k,X):
 q=M[k];v=(X-q['cameraWorldM'])@np.array(q['rotationWorldToCamera']).T;return v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2
rows={}
for name,obs in tracks.items():
 A=np.zeros((3,3));b=np.zeros(3);train=[k for k in obs if k!=269]
 for k in train:
  q=M[k];cam=np.array(q['cameraWorldM']);v=np.array(q['rotationWorldToCamera']).T@np.r_[(np.array(obs[k])-np.array(q['imageSize'])/2)/q['focalPx'],1];v/=np.linalg.norm(v);Q=np.eye(3)-np.outer(v,v);A+=Q;b+=Q@cam
 X=least_squares(lambda X:np.concatenate([proj(k,X)-obs[k] for k in train]),np.linalg.solve(A,b),loss='soft_l1',f_scale=2).x
 err={k:float(np.linalg.norm(proj(k,X)-xy)) for k,xy in obs.items()};rows[name]={'worldM':X.tolist(),'facadeLocalEAlongHeightM':[float((X[[0,2]]-C)@E),float((X[[0,2]]-C)@T),float(X[1])],'trainingMedianPx':float(np.median([err[k] for k in train])),'reservedErrorPx':err[269],'accepted':max(err[k] for k in train)<5 and err[269]<5,'errors':err}
rep={'tracks':rows,'reservedTrainingView':269,'limits':'One visible clerestory endpoint supported, other is not reliable (occlusion/mark ambiguity). Width/depth of raised roof assembly retained as inferred. No holdout use.'};(d/'roof-897-public.json').write_text(json.dumps(rep,indent=2));print(rep)
