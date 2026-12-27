"""Triangulate the northern under-construction tower's visible roof and cladding transition.
Manual landmark picks from eight original-calibrated dusk training views, reserve57 excluded.
Observed landmarks are not surveyed and façade lower extent is partially occluded.
"""
import json,numpy as np
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-construction-1951';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')
f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
# (row, left roof edge, right roof edge, central cladding break) at 840x600.
rows={47:[[783.5,243],[800,244],[792,278]],50:[[780.5,244],[797.5,244],[789,278]],53:[[777.5,244],[794.5,244],[786,278]],56:[[773.5,245],[791,245],[782,278]],59:[[770.5,246],[788,246],[779,279]],62:[[768,246],[785.5,246],[777,279]],65:[[765,246],[783,245],[774,280]],68:[[762,247],[780,247],[771,280]]}
W,H,F=840,600,432.
def ray(xy):
 x,y=xy;v=f+(x-(W-1)/2)*r/F-(y-(H-1)/2)*u/F;return v/np.linalg.norm(v)
def fit(ids,k):
 A=[];B=[]
 for ix in ids:
  v=ray(rows[ix][k]); M=np.eye(3)-np.outer(v,v);A.append(M);B.append(M@D['C'][ix])
 return np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0]
def project(p,i):
 v=p-D['C'][i];z=v@f;return np.array([(W-1)/2+F*(v@r)/z,(H-1)/2-F*(v@u)/z])
names=['roofLeft','roofRight','claddingBreak'];results={}
for k,name in enumerate(names):
 p=fit(rows,k);e=[float(np.linalg.norm(project(p,i)-rows[i][k])) for i in rows]; cv=[float(np.linalg.norm(project(fit([j for j in rows if j!=i],k),i)-rows[i][k])) for i in rows]
 results[name]={'worldXYZ':p.tolist(),'medianResidualPx':float(np.median(e)),'leaveOneTrainingStationOutMedianPx':float(np.median(cv)),'residualsPx':e,'cvPx':cv}
a,b,c=[np.array(results[n]['worldXYZ']) for n in names]
out={'limits':'Manual training landmark picks on externally calibrated 840x600 perspective. Tower identity, hidden lower extent, footprint depth and actual engineering dimensions unverified. No reserve57 fit. Approximate visual reconstruction only.','observations':rows,'results':results,'roofWidthEstimateM':float(np.linalg.norm(a-b)),'roofToCladdingBreakHeightM':float((a[1]+b[1])/2-c[1])}
(O/'construction-tower-fit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
# Constrain both roof edges to shared height and a vertical, locally planar visible face.
# Independent point triangulation is ill-conditioned: no reliable footprint/depth.
from scipy.optimize import least_squares
C0=D['C'][list(rows)].mean(axis=0)
direction=(a+b)/2-C0;direction[1]=0;direction/=np.linalg.norm(direction)
side=np.cross(direction,[0,1,0]);side/=np.linalg.norm(side)
# side orientation must match image-right
if side@r<0:side=-side
def points(p):
 center=np.array(p[:3]); width=p[3]; h=p[4]
 return np.array([center-side*width/2,center+side*width/2,center-np.array([0,h,0])])
def fitplane(ids):
 def fun(p):
  P=points(p);return np.concatenate([project(P[k],i)-rows[i][k] for i in ids for k in range(3)])
 start=[*(a+b)/2,70,130]
 o=least_squares(fun,start,bounds=([0,30,-3000,15,25],[3000,450,200,220,300]),loss='soft_l1',f_scale=1.0)
 return o.x,points(o.x)
p,P=fitplane(rows);e=[np.linalg.norm(project(P[k],i)-rows[i][k]) for i in rows for k in range(3)]
cv=[]
for i in rows:
 pp,Q=fitplane([j for j in rows if j!=i]); cv.extend([np.linalg.norm(project(Q[k],i)-rows[i][k]) for k in range(3)])
out['constrainedVerticalVisibleFace']={'limits':'Fixed mean-face orientation toward the training camera path, roof horizontal; visible rectangle width and face center are joint-fit, footprint depth remains inferred.','centerXYZ':p[:3].tolist(),'widthM':float(p[3]),'roofToCladdingBreakM':float(p[4]),'faceSideXYZ':side.tolist(),'normalXYZ':direction.tolist(),'medianResidualPx':float(np.median(e)),'leaveOneStationOutMedianPx':float(np.median(cv)),'maxResidualPx':float(max(e)),'roofEndpointsXYZ':P[:2].tolist()}
(O/'construction-tower-fit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['constrainedVerticalVisibleFace'],indent=2))
