"""Private training-only point triangulation for static scenic dock roof.
Independent reserved photo checks; reject seams with weak source evidence."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(c['row']):c for c in json.loads((R/'fixed-dock-source-camera-private.json').read_text())};marks=json.loads((R/'fixed-dock-corner-marks-private.json').read_text())
def project(i,P):
 c=cal[i];A=np.asarray(c['cameraFrame']);q=A@(P-C[i]);return np.asarray(c['principal'])+c['focalPx']*q[:2]/q[2]
def ray(i,p):
 c=cal[i];A=np.asarray(c['cameraFrame']);d=np.r_[(np.asarray(p)-c['principal'])/c['focalPx'],1.]@A;return d/np.linalg.norm(d)
out={}
for name,m in marks.items():
 A=[];B=[]
 for k,p in m['training'].items():
  i=int(k);d=ray(i,p);M=np.eye(3)-np.outer(d,d);A.append(M);B.append(M@C[i])
 Q=np.linalg.lstsq(np.vstack(A),np.hstack(B),rcond=None)[0]
 def err(P):return np.hstack([project(int(i),P)-p for i,p in m['training'].items()])
 P=least_squares(err,Q,loss='soft_l1',f_scale=3).x
 check={part:[float(np.linalg.norm(project(int(i),P)-p)) for i,p in m[part].items()]for part in ['training','reserve']}
 depth=min(np.dot(P-C[int(i)],ray(int(i),p))for part in m.values() for i,p in part.items())
 out[name]=dict(point=P.tolist(),trainingErrorsPx=check['training'],reserveErrorsPx=check['reserve'],positiveDepth=bool(depth>0))
 print(name,'train med',round(np.median(check['training']),2),'reserve',np.round(check['reserve'],2),'depth',round(depth,1),flush=True)
(R/'fixed-dock-scenery-fit-private.json').write_text(json.dumps(out,indent=2))
