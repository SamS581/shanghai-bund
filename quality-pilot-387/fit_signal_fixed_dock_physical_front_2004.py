"""Constrained training fit of visible scenic dock fascia/truss plane. 
Occluded reserve endpoints evaluated as observed line segments only.
No structural or operational ferry engineering, no boarding feature."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(c['row']):c for c in json.loads((R/'fixed-dock-source-camera-private.json').read_text())};marks=json.loads((R/'fixed-dock-corner-marks-private.json').read_text());seed=json.loads((R/'fixed-dock-scenery-fit-private.json').read_text());lines=json.loads((R/'fixed-dock-fascia-truss-lines-private.json').read_text())
def project(i,P):
 q=np.asarray(cal[i]['cameraFrame'])@(P-C[i]);return np.asarray(cal[i]['principal'])+cal[i]['focalPx']*q[:2]/q[2]
def per(i,a,b,p):
 a,b=project(i,a),project(i,b);v=b-a;return float(np.cross(v,np.array(p)-a)/np.linalg.norm(v))
def unpack(x):
 a,b=x[:3],x[3:6];uy=np.array([0,1,0]);return a,b,a-x[6]*uy,b-x[6]*uy,a-x[7]*uy,b-x[7]*uy
def err(x):
 a,b,c,d,e,f=unpack(x);res=[]
 for key,P in [('fasciaLeftTop',a),('fasciaRightTop',b),('fasciaLeftLower',c),('fasciaRightLower',d)]:
  for i,p in marks[key]['training'].items():res.extend(project(int(i),P)-p)
 for i,ps in lines['trussLower']['training'].items():
  for p in ps:res.append(per(int(i),e,f,p))
 return np.array(res)
x=np.r_[seed['fasciaLeftTop']['point'],seed['fasciaRightTop']['point'],.67,2.4];lo=x.copy();hi=x.copy();lo[:6]-=3;hi[:6]+=3;lo[6:]=[.3,1.4];hi[6:]=[1.4,4.0]
fit=least_squares(err,x,bounds=(lo,hi),loss='soft_l1',f_scale=3);a,b,c,d,e,f=unpack(fit.x)
report={}
for key,aa,bb in [('fasciaTopVisible',a,b),('fasciaLowerVisible',c,d),('trussLower',e,f)]:
 report[key]={i:[abs(per(int(i),aa,bb,p))for p in ps] for i,ps in lines[key]['reserve'].items()}
print('training median abs residual',np.median(abs(err(fit.x))),'height thickness',fit.x[6:],'top span',np.linalg.norm(a-b))
for k,v in report.items():print(k,[(i,round(np.median(ps),2),round(max(ps),2))for i,ps in v.items()])
out=dict(points=dict(fasciaLeftTop=a.tolist(),fasciaRightTop=b.tolist(),fasciaLeftLower=c.tolist(),fasciaRightLower=d.tolist(),trussLeftLower=e.tolist(),trussRightLower=f.tolist()),heightM=float(fit.x[6]),deckDropM=float(fit.x[7]),spanM=float(np.linalg.norm(a-b)),trainingMedianAbsResidualPx=float(np.median(abs(err(fit.x)))),reserveLineResidualPx=report)
(R/'fixed-dock-physical-front-fit-private.json').write_text(json.dumps(out,indent=2))
