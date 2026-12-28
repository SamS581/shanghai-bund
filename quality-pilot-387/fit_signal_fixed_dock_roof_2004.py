"""Fit visible blue scenic canopy ridge to a parallel source-constrained
front fascia. Source-based visual mass and material only; no engineering."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(c['row']):c for c in json.loads((R/'fixed-dock-source-camera-private.json').read_text())};q=json.loads((R/'fixed-dock-physical-front-fit-private.json').read_text());m=json.loads((R/'fixed-dock-blue-roof-lines-private.json').read_text());end=json.loads((R/'fixed-dock-corner-marks-private.json').read_text())['blueRightTop']['training']
a,b=[np.array(q['points'][k])for k in ('fasciaLeftTop','fasciaRightTop')];u=b-a;u[1]=0;u/=np.linalg.norm(u);v=np.cross(u,[0,1,0]);v/=np.linalg.norm(v);Y=np.array([0,1,0.])
def project(i,P):
 q=np.asarray(cal[i]['cameraFrame'])@(P-C[i]);return np.asarray(cal[i]['principal'])+cal[i]['focalPx']*q[:2]/q[2]
def pp(x):
 d=x[0]*v+x[1]*Y;return a+d,b+d+x[2]*u
def per(i,a,b,p):
 a,b=project(i,a),project(i,b);t=b-a;w=np.asarray(p)-a;return (t[0]*w[1]-t[1]*w[0])/np.linalg.norm(t)
def cost(x):
 A,B=pp(x);f=[]
 for i,ps in m['training'].items():
  for p in ps:f.append(per(int(i),A,B,p))
 for i,p in end.items():f.extend(project(int(i),B)-p)
 return np.array(f)
fit=least_squares(cost,[0,.8,0],bounds=([-4,.25,-2],[4,2.,2]),loss='soft_l1',f_scale=3);A,B=pp(fit.x);reserve={i:[abs(per(int(i),A,B,p))for p in ps] for i,ps in m['reserve'].items()}
print('offset, rise, length adjustment',fit.x,'training',np.median(abs(cost(fit.x))),'reserve',[(i,np.median(r),max(r))for i,r in reserve.items()])
(R/'fixed-dock-blue-roof-fit-private.json').write_text(json.dumps(dict(ridgeLeft=A.tolist(),ridgeRight=B.tolist(),offsetM=float(fit.x[0]),riseM=float(fit.x[1]),lengthAdjustmentM=float(fit.x[2]),trainingMedianAbsResidualPx=float(np.median(abs(cost(fit.x)))),reserveLineResidualPx=reserve),indent=2))
