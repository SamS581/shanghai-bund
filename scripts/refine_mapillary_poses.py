"""Refine three close-baseline equirectangular views with sparse, static tie
points, GPS/heading priors, and independent held-out tracks. The datum and
scale remain approximate; this is not a survey."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix
p=argparse.ArgumentParser();p.add_argument('report',type=Path);a=p.parse_args()
c=json.load(open('data/reconstruction/mapillary-2026-prom-upload.json'))['captures'][-3:]
t=json.load(open('data/reconstruction/mapillary-2026-sparse.json'))['threeViewTracks']
C=np.array([v['cameraLocalM'] for v in c]); R=np.array([v['rotationCameraToWorld'] for v in c])
uv=np.array([[o['pixel'] for o in s['observations']] for s in t])
az=uv[...,0]/2048*2*np.pi;el=(.5-uv[...,1]/1024)*np.pi
r=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
X=np.array([s['xyz'] for s in t]); rng=np.random.default_rng(2026); hold=np.sort(rng.choice(len(t),12,replace=False));train=np.setdiff1d(np.arange(len(t)),hold)
# Anchor the first camera pose and allow local correction of others.
def poses(q):
 cv=C.copy();rv=R.copy()
 for i in (1,2):
  j=(i-1)*6;cv[i]+=q[j:j+3];rv[i]=Rotation.from_rotvec(q[j+3:j+6]).as_matrix()@rv[i]
 return cv,rv
def rays(rv):return np.einsum('tij,ikj->tik',r,rv)
def triangulate(cv,rv,ids):
 rr=rays(rv)[ids]; M=np.eye(3)-rr[...,None]*rr[...,None,:]
 return np.linalg.solve(M.sum(1),np.einsum('tijk,ik->tj',M,cv)[...,None])[...,0]
def errors(cv,rv,ids,xyz):
 rr=rays(rv)[ids];d=xyz[:,None]-cv;d/=np.linalg.norm(d,axis=-1,keepdims=True)
 return np.degrees(np.arccos(np.clip((d*rr).sum(-1),-1,1)))
def residual(q):
 cv,rv=poses(q);xx=q[12:].reshape(-1,3)
 rr=rays(rv)[train];d=xx[:,None]-cv;d/=np.linalg.norm(d,axis=-1,keepdims=True)
 priors=q[:12].reshape(2,6)/np.array([.6,.45,.8,.008,.008,.008])
 # ~1px noise. GPS and rotation priors prevent unconstrained baseline drift.
 return np.r_[((rr-d)*326).ravel(),priors.ravel()]
J=lil_matrix((len(train)*9+12,12+len(train)*3),dtype=int)
for k in range(len(train)):
 for i in range(3):
  rr=slice(k*9+i*3,k*9+i*3+3)
  if i:J[rr,(i-1)*6:i*6]=1
  J[rr,12+k*3:15+k*3]=1
for i in range(12):J[-12+i,i]=1
q=least_squares(residual,np.r_[np.zeros(12),X[train].ravel()],jac_sparsity=J.tocsr(),loss='soft_l1',f_scale=1.5,max_nfev=150,x_scale='jac')
cv,rv=poses(q.x)
def stats(cs,rs):
 e=errors(cs,rs,hold,triangulate(cs,rs,hold))
 return {'medianMaxDeg':float(np.median(e.max(1))),'medianMaxPixels':float(np.median(e.max(1))*2048/360)}
before=stats(C,R);after=stats(cv,rv)
out={'source':'andreymaznyak / Mapillary CC BY-SA 4.0','trainingTracks':len(train),'holdoutTracks':len(hold),'initial':before,'refined':after,'trainingMedianMaxPixels':float(np.median(errors(cv,rv,train,q.x[12:].reshape(-1,3)).max(1))*2048/360),'poses':[{'id':v['id'],'cameraLocalM':cv[i].tolist(),'rotationCameraToWorld':rv[i].tolist(),'positionShiftM':float(np.linalg.norm(cv[i]-C[i])),'rotationShiftDeg':float(Rotation.from_matrix(rv[i]@R[i].T).magnitude()*180/np.pi)} for i,v in enumerate(c)],'limits':'First pose fixed; camera positions and orientation constrained by priors. No surveyed vertical datum. Training and held-out tracks share the same three images; held-out tracks validate relative fit, not absolute accuracy.'}
print(json.dumps(out,indent=2));a.report.write_text(json.dumps(out,indent=2)+'\n')
