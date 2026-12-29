"""Fit visible lamp-pier landmarks from separate training image annotations.
Private pixel observations must be supplied externally. Fit intersecting
camera rays robustly; reserve camera projections never enter fitting.
"""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
C={q['row']:q for q in json.load(open(R/'original-corridor-third-rail-reference-cameras-private.json'))}
A=json.load(open(R/'original-corridor-third-pier-robust-annotations-private.json'))
D=json.load(open(R/'original-corridor-third-deck-private.json'))
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
rail=np.array(D['rail']);st=np.linspace(D['stationStart'],D['stationEnd'],len(rail))
def project(v,q):
 z=np.asarray(q['cameraFrame'])@(v-np.asarray(q['cameraLocalM']))
 return np.asarray(q['principal'])+q['focalPx']*z[:2]/z[2]
def fit(rows):
 mat=[];rhs=[]
 for i,u,v in rows:
  q=C[i];assert q['part']=='train';M=np.asarray(q['cameraFrame']);c=np.asarray(q['cameraLocalM']);d=M.T@np.r_[(np.array([u,v])-q['principal'])/q['focalPx'],1.];d/=np.linalg.norm(d);N=np.eye(3)-np.outer(d,d);mat.append(N);rhs.append(N@c)
 p=np.linalg.lstsq(np.concatenate(mat),np.concatenate(rhs),rcond=None)[0]
 def fun(v):return np.concatenate([project(v,C[i])-[u,w] for i,u,w in rows])
 o=least_squares(fun,p,loss='soft_l1',f_scale=3.)
 e=np.linalg.norm(fun(o.x).reshape(-1,2),axis=1);world=B@o.x;k=int(np.argmin(np.linalg.norm(rail[:,:2]-world[:2],axis=1)));return dict(world=world.tolist(),station=float(st[k]),railOffsetM=float(np.linalg.norm(rail[k,:2]-world[:2])),heightAboveRailGround=float(world[2]-rail[k,2]),medianPx=float(np.median(e)),maxPx=float(e.max()),rows=[int(i) for i,_,_ in rows],errors=e.tolist())
out=[]
for k,v in A.items():
 q={name:fit(rows) for name,rows in v.items() if len(rows)>=2}
 q['name']=k
 if 'base' in q and 'shade' in q:
  q['mastHeightM']=float(np.linalg.norm(np.array(q['shade']['world'])-q['base']['world']))
  q['mastXYDifferenceM']=float(np.linalg.norm(np.array(q['shade']['world'])[:2]-q['base']['world'][:2]))
 out.append(q)
 print(k,[(n,round(r['station'],1),round(r['railOffsetM'],2),round(r['heightAboveRailGround'],2),round(r['medianPx'],1),round(r['maxPx'],1))for n,r in q.items()if isinstance(r,dict)], 'mast',q.get('mastHeightM'),flush=True)
(R/'original-corridor-third-pier-triangulation-private.json').write_text(json.dumps(out,indent=2))
