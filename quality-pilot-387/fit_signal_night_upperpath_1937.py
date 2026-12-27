"""Manual cross-time architectural landmark pilot after automated matching failed.
Training only world landmark coordinates from calibrated dusk views; fit camera orientations
and focal with GPS prior. One reserved landmark per photo; not sufficient to certify
photometric independence or low pixel pose error, keep unqualified if residuals poor.
"""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-night-calibrated-1934';D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C']
W,H,F=1400,1000,720.;NW,NH=1200,900
f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0.,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
# Hand annotated repeatable, visually inspected source landmarks; pixel precision limited by blur.
ann={
 'near_heritage_turret_top':{47:[137,318],50:[164,338],56:[204,354],62:[248,377],68:[294,391]},
 'historic_dome_spire':{47:[404,410],50:[407,414],56:[413,418],62:[420,424],68:[431,431]},
 'clock_tower_spire':{47:[481,388],50:[478,390],56:[479,397],62:[482,404],68:[491,409]},
 'clock_face_centre':{47:[480,425],50:[477,431],56:[478,434],62:[482,437],68:[492,443]},
 'far_rectangular_tower_roof':{47:[1168,371],50:[1164,372],56:[1155,374],62:[1145,380],68:[1137,381]}}
def ray(p):
 a=f+(p[0]-(W-1)/2)*r/F-(p[1]-(H-1)/2)*u/F;return a/np.linalg.norm(a)
def proj(x,i):
 d=x-C[i];z=d@f;return np.array([(W-1)/2+F*(d@r)/z,(H-1)/2-F*(d@u)/z])
pts={}
for name,v in ann.items():
 Q=[np.eye(3)-np.outer(ray(p),ray(p))for p in v.values()];p=np.linalg.solve(sum(Q),sum(q@C[i]for q,i in zip(Q,v)))
 err=np.array([np.linalg.norm(proj(p,i)-a)for i,a in v.items()]);pts[name]={'XYZ':p.tolist(),'duskMedianPx':float(np.median(err)),'duskMaxPx':float(err.max()),'sourceViews':len(v),'positiveDepth':bool(all((p-C[i])@f>0 for i in v))}
names=list(ann);X=np.asarray([pts[n]['XYZ']for n in names]);test=3;train=np.array([0,1,2,4])
night={
 'night-1103424258337184.jpg':[[327,374],[456,445],[497,430],[497,449],[959,409]],
 'night-812503328459109.jpg':[[374,381],[496,445],[539,431],[540,450],[1025,388]],
 'night-1356157619574529.jpg':[[252,365],[403,436],[453,420],[453,438],[902,405]]}
gps={q['file']:q['approxGPSXZ']for q in json.load(open(O/'night-camera-calibration-public.json'))['results']}
ground={q['file']:next(h['z']for h in q['hits']if h['object']=='1656 upper path scoped to fitted landward edge' and not h['hiddenRender']) for q in json.load(open(O/'night-all-surface-ray-audit-public.json')) if q['hits']}
base=np.stack([r,-u,f]);rot0=Rotation.from_matrix(base).as_rotvec()
out=[]
for name,uv in night.items():
 U=np.asarray(uv);gx,gz=gps[name]
 def project(q):
  rot=Rotation.from_rotvec(q[:3]).as_matrix();xyz=np.array([gx,ground[name]+1.65,gz]);loc=(X-xyz)@rot.T;foc=np.exp(q[3]);return loc[:,:2]/loc[:,2:]*foc+np.array([(NW-1)/2,(NH-1)/2])
 def res(q):
  return np.r_[(project(q)[train]-U[train]).ravel(),.8*(q[3]-np.log(760))]
 sol=least_squares(res,np.r_[rot0,np.log(760)],bounds=([-np.pi*2]*3+[np.log(450)],[np.pi*2]*3+[np.log(1500)]),loss='soft_l1',f_scale=4,max_nfev=300)
 q=sol.x;pred=project(q);e=np.linalg.norm(pred-U,axis=1);rot=Rotation.from_rotvec(q[:3]).as_matrix()
 # Only one reserved point and manual low-light blurred landmarks; not a certified pose even if close.
 out.append({'file':name,'role':'reserve appearance'if '812503' in name else 'training appearance','cameraCentreXYZ':[gx,ground[name]+1.65,gz],'focalAt1200':float(np.exp(q[3])),'worldToCamera':rot.tolist(),'trainMedianPx':float(np.median(e[train])),'reservedClockFaceErrorPx':float(e[test]),'errorsByLandmark':dict(zip(names,map(float,e))),'status':'approximate manual candidate only'})
rep={'limits':'Approximate hand-matched cross-time landmarks in provided training images, distant depth and blurred night features uncertain. Camera x/z held at original computed GPS, camera height 1.65m above existing render-visible terrain (may be wrong for the true raised promenade); only four landmarks fit orientation/focal, one withheld clock face. Too few independent landmarks for qualified exact night comparisons. No source reserve color fitted to scene.','landmarkTriangulation':pts,'poses':out}
(O/'night-manual-upperpath-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
