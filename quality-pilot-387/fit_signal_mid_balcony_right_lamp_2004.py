"""Fit a source-corresponded vertical lamp diffuser beside the mid-balcony
curved rail. Fit training only, report distinct full-photo reserves."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(x['row']):x for x in json.loads((R/'mid-balcony-angled-stair-source-camera-private.json').read_text())};m=json.loads((R/'mid-balcony-right-lamp-marks-private.json').read_text())
def project(P,i):
 q=cal[i];v=np.asarray(q['cameraFrame'])@(P-C[i]);return np.asarray(q['principal'])+q['focalPx']*v[:2]/v[2]
def to_ray(p,i):
 q=cal[i];v=np.asarray(q['cameraFrame']).T@np.r_[(np.asarray(p)*1.5-np.asarray(q['principal']))/q['focalPx'],1.];return v/np.linalg.norm(v)
P=[]
for kind in ('top','bottom'):
 mats=[];rhs=[]
 for i,p in m['training'].items():
  i=int(i);v=to_ray(p[kind],i);M=np.eye(3)-np.outer(v,v);mats.append(M);rhs.append(M@C[i])
 P.append(np.linalg.lstsq(np.sum(mats,0),np.sum(rhs,0),rcond=None)[0])
x0=[(P[0][0]+P[1][0])/2,(P[0][2]+P[1][2])/2,P[0][1],P[1][1]]
def pts(x):return {'top':np.array([x[0],x[2],x[1]]),'bottom':np.array([x[0],x[3],x[1]])}
def resid(x,part):
 q=pts(x);return np.concatenate([project(q[kind],int(i))-np.asarray(mark[kind])*1.5 for i,mark in m[part].items() for kind in ('top','bottom')])
f=least_squares(lambda x:resid(x,'training'),x0,loss='soft_l1',f_scale=3.)
q=pts(f.x);reps={k:np.linalg.norm(resid(f.x,k).reshape(-1,2),axis=1).tolist() for k in ('training','reserve')}
print('diffuser height',q['top'][1]-q['bottom'][1],'training errors',np.round(reps['training'],2),'reserve errors',np.round(reps['reserve'],2),flush=True)
d={'top':q['top'].tolist(),'bottom':q['bottom'].tolist(),'residualsNativePx':reps};(R/'mid-balcony-right-lamp-fit-private.json').write_text(json.dumps(d,indent=2))
pub={'trainingViews':len(m['training']),'reserveViews':len(m['reserve']),'diffuserHeightM':float(q['top'][1]-q['bottom'][1]),'trainingMedianNativePx':float(np.median(reps['training'])),'reserveMedianNativePx':float(np.median(reps['reserve'])),'reserveMaximumNativePx':float(np.max(reps['reserve'])),'limits':'Vertical physical diffuser axis triangulated from matched top/bottom visible luminous panel boundaries. Ground support and duplicate geometry require actual scene audit; not measured lighting output.'}
print(pub);(R/'mid-balcony-right-lamp-fit-public.json').write_text(json.dumps(pub,indent=2))
