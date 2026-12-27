"""Fit the actual curved rail support post centers and top cap from two
registered training panoramas. Third training view against triangulated points
is an independent geometry check; final whole reserve views remain unused."""
import numpy as np,json
from pathlib import Path
O=Path('journey-expansion-1493/signal-near-rail-1967');f=json.load(open(O/'wall-detail-camera-frames-private.json'))
# Annotation in 900x600 working images. End cap and post-foot at center of visible black plate.
obs={67: {'top':[[310,232],[382,243],[456.5,256.5],[543.5,268.5],[636,281],[741.5,295]],'foot':[[307.5,280],[376,289],[454.5,301.5],[535.5,316],[627.5,330],[726.5,347.5]]},
     68: {'top':[[340,227],[392,242],[450.5,259],[520.5,278.5],[604,300],[703,328]],'foot':[[335,258],[386,278],[444.5,297],[511.5,320],[590,345],[687,365]]}}
def ray(i,p):
 q=f[str(i)];r=np.array([p[0]*2-q['W']/2,p[1]*2-q['H']/2,q['F']]);r=np.array(q['frame']).T@r;r/=np.linalg.norm(r);return np.array(q['C']),r
def project(i,p):
 q=f[str(i)];r=np.array(q['frame'])@(p-np.array(q['C']));return (r[:2]/r[2]*q['F']+[q['W']/2,q['H']/2])*.5
P={}
for part in ['top','foot']:
 pts=[]
 for j in range(6):
  mats=[];rhs=[]
  for i in obs:
   c,r=ray(i,obs[i][part][j]);A=np.eye(3)-np.outer(r,r);mats.append(A);rhs.append(A@c)
  X=np.linalg.solve(sum(mats),sum(rhs));err={i:float(np.linalg.norm(project(i,X)-obs[i][part][j]))for i in obs}
  pts.append(X);print(part,j,np.round(X,3),'err', {i:round(x,2)for i,x in err.items()},'predict69',np.round(project(69,X),1))
 P[part]=np.array(pts)
print('post heights',P['top'][:,1]-P['foot'][:,1]);print('post intervals',np.linalg.norm(np.diff(P['foot'],axis=0),axis=1));print('foot/top linearity')
for k,p in P.items():
 c=p.mean(0);u,s,v=np.linalg.svd(p-c);dist=np.linalg.norm((p-c)-np.outer((p-c)@v[0],v[0]),axis=1);print(k,dist)
np.savez_compressed(O/'stairwall-guard-post-triangulated-private.npz',**P)
(O/'stairwall-guard-post-triangulated-public.json').write_text(json.dumps({'trainingViews':[67,68],'posts':6,'heightMeters':(P['top'][:,1]-P['foot'][:,1]).tolist(),'intervalMeters':np.linalg.norm(np.diff(P['foot'],axis=0),axis=1).tolist(),'limits':'Manual two-view center triangulation. Verify against third training photo and final independent reserves before selection. Cropped end foot approximate.'},indent=2))
