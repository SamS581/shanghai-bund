"""Actual 2026 ring photos: triangulate visible Pearl Tower antenna tip,
upper sightseeing sphere center and lower sphere center. Manual picks
on 1/4-resolution cropped panoramas. Two entire training-role source
views excluded from geometry fit. Does not use appearance-reserve photos."""
import json,numpy as np,math
from pathlib import Path
from scipy.optimize import least_squares
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'pearl-ring-tower-calibration-1529';c=json.load(open(D/'crops-1529-private.json'))
# Local crop x, y (before montage labels), picks from actual source.
PICKS=np.array([[[108,119],[109,187],[110,353]],[[111,99],[111,161],[109,323]],[[113,107],[113,165],[113,332]],[[115,132],[113,201],[113,362]],[[117,151],[117,230],[117,381]],[[113,160],[113,244],[114,386]],[[114,156],[114,230],[114,385]],[[111,128],[111,202],[112,360]]],float)
# Refine visually picked sphere centers approximately; avoid overfit.
roles=np.array([True,True,False,True,True,True,False,True]);C=np.array([q['C']for q in c]);R=np.array([q['R']for q in c]);W=c[0]['sourceW'];H=c[0]['sourceH'];x0=np.array([q['x0']for q in c]);xy=PICKS.copy();xy[:,:,0]=(xy[:,:,0]+x0[:,None])%W
theta=(xy[:,:,0]+.5)/W*2*np.pi;el=(.5-(xy[:,:,1]+.5)/H)*np.pi;d=np.stack([np.sin(theta)*np.cos(el),np.sin(el),-np.cos(theta)*np.cos(el)],-1);u=np.einsum('nij,nkj->nki',R,d)
def proj(X):
 v=np.asarray(X)[None]-C[:,None];q=np.einsum('nki,nij->nkj',v,R);dep=np.linalg.norm(q,axis=-1);xx=np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*W/(2*np.pi)-.5;yy=(.5-np.arcsin(np.clip(q[...,1]/dep,-1,1))/np.pi)*H-.5
 return np.stack([xx,yy],-1)
def residual(X):
 v=proj(X);e=v-xy;e[...,0]=(e[...,0]+W/2)%W-W/2;return e
# Shared axis constrained with independent metric heights, slight
# horizontal offsets allowed in free landmark fit; report both.
def fitfree(k):
 z=u[roles,k];O=C[roles];Q=np.eye(3)[None]-z[:,:,None]*z[:,None,:];return np.linalg.solve(Q.sum(0),np.einsum('nij,nj->i',Q,O))
free=np.array([fitfree(k)for k in range(3)])
def pos(x):
 return np.array([[x[0],x[2],x[1]],[x[0],x[3],x[1]],[x[0],x[4],x[1]]])
start=[np.median(free[:,0]),np.median(free[:,2]),*free[:,1]]
fit=least_squares(lambda x:residual(pos(x))[roles].ravel(),start,loss='soft_l1',f_scale=2.,max_nfev=200);x=fit.x;X=pos(x);res=residual(X);prior=np.array([[883.4889083593732,468+2.5576844624626,-251.6992518569958],[883.4889083593732,275+2.5576844624626,-251.6992518569958],[883.4889083593732,96+2.5576844624626,-251.6992518569958]])
# For pure axis compare refit landmark heights at both candidate axes.
def axisfit(axis):
 y=least_squares(lambda a:residual(np.array([[axis[0],b,axis[1]]for b in a]))[roles].ravel(),x[2:],loss='soft_l1',f_scale=2.).x;return np.array([[axis[0],b,axis[1]]for b in y])
prev=axisfit([883.4889083593732,-251.6992518569958]);osm=axisfit([869.056476808485,-244.62012087734334])
def metric(X,sel):
 e=np.linalg.norm(residual(X)[sel],axis=-1);return {'medianPx':float(np.median(e)),'maxPx':float(e.max()),'count':int(e.size)}
rep={'trainingViews':int(roles.sum()),'geometryReservedViews':int((~roles).sum()),'photoRole':'all TRAIN role; two whole train-role views reserved for geometric evaluation, not appearance holdouts','sourceResolution':[W,H],'freeLandmarkXYZ':free.tolist(),'sharedAxisLandmarkXYZ':X.tolist(),'oldSharedAxisXZ':prior[0,[0,2]].tolist(),'mapFootprintCenterXZ':osm[0,[0,2]].tolist(),'axisShiftFromOldM':float(np.linalg.norm(X[0,[0,2]]-prev[0,[0,2]])),'axisShiftFromMapM':float(np.linalg.norm(X[0,[0,2]]-osm[0,[0,2]])),'oldAxisRefitHeightReserve':metric(prev,~roles),'mapAxisRefitHeightReserve':metric(osm,~roles),'newAxisReserve':metric(X,~roles),'newAxisTrain':metric(X,roles),'limits':'Manual approximate visible landmarks, bright bloom and spherical centers may bias height. Provider rotations and 4.2m deck prior not surveyed. Joint candidate axis separate from existing Bund model; no promotion without geometry/render comparison.'}
(D/'tower-axis-1529-public.json').write_text(json.dumps(rep,indent=2));(D/'tower-landmark-picks-1529-private.json').write_text(json.dumps({'picks':PICKS.tolist(),'trainRoles':roles.tolist()}));print(rep,flush=True)
# overlay actual spheres on cropped source montage, using no external
# source or generated image. Keep private because source derived.
from PIL import Image,ImageDraw
I=Image.open('/tmp/tower-ring-crops-1529.jpg').convert('RGB');d=ImageDraw.Draw(I)
for i in range(len(c)):
 a=(i%4)*260;b=(i//4)*520+20
 for Q,color in [(prev,'#ff7043'),(X,'#65ff78')]:
  z=proj(Q)[i];z[:,0]=(z[:,0]-x0[i]+W/2)%W-W/2
  for xx,yy in z:
   d.line((a+xx-7,b+yy,a+xx+7,b+yy),fill=color,width=2);d.line((a+xx,b+yy-7,a+xx,b+yy+7),fill=color,width=2)
I.save(D/'tower-landmark-overlay-1529-private.jpg',quality=94)
