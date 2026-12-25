"""The measured 928 corner falls inside the mapped footprint of
Jiushi Commercial Building (OSM way 380339829). Fit two roof axes and
additional visible edge positions from native training crops; retain
mapped podium. No independent whole-panorama colors in fitting."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
d=Path('quality-pilot-387/hsbc-south-flank-903');r=json.load(open(d/'rear-tower-928-public.json'));M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']};C=np.array(r['worldRoofCornerM']);ev={int(k):v for k,v in r['roofSilhouetteEvidence'].items()};train=r['trainingCameras']
def project(k,X):
 q=M[k];v=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;return v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2
def ray(k,u):
 q=M[k];v=np.array(q['rotationWorldToCamera']).T@np.r_[(np.array(u)-np.array(q['imageSize'])/2)/q['focalPx'],1];return np.array(q['cameraWorldM']),v/np.linalg.norm(v)
def dirs(a):
 t=np.deg2rad(float(a));return np.array([np.cos(t),0,np.sin(t)]),np.array([-np.sin(t),0,np.cos(t)])
def slope(k,D):
 v=project(k,C+D)-project(k,C);return v[1]/v[0],v[0]
def residual(a):
 A,B=dirs(a[0]);out=[]
 for k in train:
  x=slope(k,A);y=slope(k,B);out+=list(np.array(sorted([x[0],y[0]]))-[ev[k]['leftSlope'],ev[k]['rightSlope']])
 return out
sol=[least_squares(residual,[a],bounds=([-179.99],[179.99]),loss='soft_l1',f_scale=.06) for a in np.arange(-175,180,15)];a=min(sol,key=lambda q:q.cost).x[0];A,B=dirs(a)
if slope(268,A)[0]>slope(268,B)[0]:A,B=B,A
if slope(268,A)[1]>0:A=-A
if slope(268,B)[1]<0:B=-B
print('axes',A,B,'residual',np.median(np.abs(residual([a]))))
# Clearly visible main roof shoulder left and rightmost upper wall edges.
tracks={'mainGlassCornerBand':{244:[478,211],256:[380,210],268:[293,208],280:[239,205],292:[174,206],305:[158,204]},'leftShoulder':{244:[420,225],256:[323,217],268:[241,210],280:[185,207],292:[118,203],305:[101,198]},
'rightWallUpper':{268:[600,224],280:[539,225],292:[469,223],305:[455,224]}}
rows={}
for name,tr in tracks.items():
 ks=[k for k in tr if k not in [305]];P=np.zeros((3,3));b=np.zeros(3)
 for k in ks:
  cam,v=ray(k,tr[k]);Q=np.eye(3)-np.outer(v,v);P+=Q;b+=Q@cam
 X=np.linalg.lstsq(P,b,rcond=None)[0];X=least_squares(lambda X:np.concatenate([project(k,X)-tr[k] for k in ks]),X,loss='soft_l1',f_scale=2).x
 errs={k:float(np.linalg.norm(project(k,X)-u)) for k,u in tr.items()};diff=X-C
 rows[name]={'worldM':X.tolist(),'trainingMedianPx':float(np.median([errs[k] for k in ks])),'reserved305Px':errs[305],'deltaAlongAxesM':[float(diff@A),float(diff@B)],'deltaHeightM':float(diff[1]),'accepted':bool(np.median([errs[k] for k in ks])<4 and errs[305]<8)}
 print(name,rows[name])
rep={'identity':'Jiushi Commercial Building (mapped footprint candidate; source-confirmed address)','osmWay':380339829,'identitySources':['https://mapcarta.com/W380339829','https://tauruseco.com/projects/jiushi-business-building-huangpu-district-shanghai','https://visa.vfsglobal.com/chn/en/sgp/attend-centre/Shanghai'],'mappedPodiumBlenderBounds':[[-288.72,-225.57,-3.4],[-195.28,-144.88,15.1]],'roofCornerWorldM':C.tolist(),'leftAxisWorld':A.tolist(),'rightAxisWorld':B.tolist(),'slopeMedianResidual':float(np.median(np.abs(residual([a])))),'wallEdgeTracks':rows,'limits':'Physical roof location measured. Axes approximate from silhouette. Exact hidden lower, rear, and rooftop machinery are not measured. Identity inferred from measured position inside mapped footprint and confirmed address, not asserted by photo signage.'}
(d/'jiushi-axes-929-public.json').write_text(json.dumps(rep,indent=2));(d/'jiushi-wall-tracks-929-private.json').write_text(json.dumps(tracks,indent=2))
