"""Fit the observed thin rear panel top as a line, not point-to-point
endpoint correspondences. Source rays define per-camera viewing planes;
derive the best common 3D line, estimate interval relative to front guard.
The interval and lower extent remain modeled until independent evidence."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(x['row']):x for x in json.loads((R/'mid-balcony-angled-stair-source-camera-private.json').read_text())};m=json.loads((R/'mid-balcony-rear-panel-line-marks-private.json').read_text());fit=json.loads((R/'mid-balcony-curved-rail-fit-private.json').read_text())
def ray(i,p):
 q=cal[i];v=np.asarray(q['cameraFrame']).T@np.r_[(np.asarray(p)*1.5-np.asarray(q['principal']))/q['focalPx'],1.];return v/np.linalg.norm(v)
def project(P,i):
 q=cal[i];v=np.asarray(q['cameraFrame'])@(P-C[i]);return np.asarray(q['principal'])+q['focalPx']*v[:2]/v[2]
ids=[int(k)for k in m['training']];normals=[]
for i in ids:
 a,b=[ray(i,p)for p in m['training'][str(i)]];n=np.cross(a,b);n/=np.linalg.norm(n);normals.append(n)
N=np.array(normals);_,_,V=np.linalg.svd(N);direction=V[-1];direction*=np.sign(direction[2])
rhs=np.array([n@C[i]for n,i in zip(N,ids)]);p0=np.linalg.lstsq(np.vstack([N,direction]),np.r_[rhs,0],rcond=None)[0]
mid=np.mean([fit[k]['point']for k in ['lowerLeftCurveEnd','lowerRightEnd']],axis=0);p0+=direction*np.dot(mid-p0,direction)
# Refine local pose in actual reprojection, anchored line parameter at mid point.
def err(p,d,i):
 l=np.cross(np.r_[project(p-3*d,i),1],np.r_[project(p+3*d,i),1]);l/=np.linalg.norm(l[:2]);return np.array([l@np.r_[np.array(x)*1.5,1]for x in m['training'][str(i)]])
def res(x):
 p=x[:3];d=x[3:];d/=np.linalg.norm(d);return np.r_[np.concatenate([err(p,d,i)for i in ids]),np.dot(p-mid,d)*.05,np.linalg.norm(x[3:])-1]
f=least_squares(res,np.r_[p0,direction],loss='soft_l1',f_scale=3.)
p=f.x[:3];d=f.x[3:]/np.linalg.norm(f.x[3:]);d*=np.sign(d[2]);errors=[np.abs(err(p,d,i)).tolist() for i in ids]
B=np.asarray(fit['lowerLeftCurveEnd']['point']);E=np.asarray(fit['lowerRightEnd']['point']);S=np.asarray(fit['signCenter']['point'])
# Estimate interval by projected front B/C station and account outward offset.
Q=p+d*np.dot(B-p,d);T=p+d*np.dot(E-p,d)
print('line',p,d,'errors',errors,'endpoints',Q,T,'sign to line',np.linalg.norm(S-(p+d*np.dot(S-p,d))),flush=True)
rep={'linePoint':p.tolist(),'direction':d.tolist(),'estimatedFrontStationEndpoints':[Q.tolist(),T.tolist()],'trainReprojectionPerpendicularNativePx':errors};(R/'mid-balcony-rear-panel-line-fit-private.json').write_text(json.dumps(rep,indent=2))
pub={'trainingViews':len(ids),'medianPerpendicularNativePx':float(np.median(np.array(errors))),'maxPerpendicularNativePx':float(np.max(np.array(errors))),'estimatedLengthM':float(np.linalg.norm(T-Q)),'limits':'Line fit only; exact panel endpoints, depth and floor shape not independently verified. Do not cut walking surfaces based on this alone.'};print(pub);(R/'mid-balcony-rear-panel-line-fit-public.json').write_text(json.dumps(pub,indent=2))
