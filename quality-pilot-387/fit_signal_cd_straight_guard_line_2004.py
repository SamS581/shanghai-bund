"""Fit actual straight source rail between C/D stone piers across calibrated
camera viewing planes with two entirely withheld views. Not exact endpoints:
existing source-measured pier faces determine attachment only after audit."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(x['row']):x for x in json.loads((R/'cd-straight-guard-source-camera-private.json').read_text())};m=json.loads((R/'cd-straight-guard-line-marks-private.json').read_text());F=1.25
def ray(i,p):
 q=cal[i];v=np.asarray(q['cameraFrame']).T@np.r_[(np.asarray(p)*F-np.asarray(q['principal']))/q['focalPx'],1.];return v/np.linalg.norm(v)
def project(P,i):
 q=cal[i];v=np.asarray(q['cameraFrame'])@(P-C[i]);return np.asarray(q['principal'])+q['focalPx']*v[:2]/v[2]
ids=[int(k)for k in m['training']];N=[]
for i in ids:
 a,b=[ray(i,p)for p in m['training'][str(i)]];n=np.cross(a,b);n/=np.linalg.norm(n);N.append(n)
N=np.array(N);_,_,V=np.linalg.svd(N);d=V[-1];d*=np.sign(d[2]);rhs=np.array([n@C[i]for n,i in zip(N,ids)]);p=np.linalg.lstsq(np.vstack([N,d]),np.r_[rhs,0],rcond=None)[0];mid=np.array([204.7,-1.85,510.8]);p+=d*np.dot(mid-p,d)
def err(p,d,i,part):
 l=np.cross(np.r_[project(p-6*d,i),1],np.r_[project(p+6*d,i),1]);l/=np.linalg.norm(l[:2]);return np.array([l@np.r_[np.array(x)*F,1]for x in m[part][str(i)]])
def res(x):
 p=x[:3];d=x[3:];d/=np.linalg.norm(d);return np.r_[np.concatenate([err(p,d,i,'training')for i in ids]),np.dot(p-mid,d)*.05,np.linalg.norm(x[3:])-1]
f=least_squares(res,np.r_[p,d],loss='soft_l1',f_scale=3.)
p=f.x[:3];d=f.x[3:]/np.linalg.norm(f.x[3:]);d*=np.sign(d[2]);rows={part:[np.abs(err(p,d,int(i),part)).tolist() for i in m[part]]for part in ['training','reserve']}
print('line',p,d,'errors',rows,flush=True)
dct={'linePoint':p.tolist(),'direction':d.tolist(),'errorsPerpendicularNativePx':rows};(R/'cd-straight-guard-line-fit-private.json').write_text(json.dumps(dct,indent=2))
pub={'trainingViews':len(m['training']),'reserveViews':len(m['reserve']),'trainingMedianNativePx':float(np.median(rows['training'])),'reserveMedianNativePx':float(np.median(rows['reserve'])),'reserveMaximumNativePx':float(np.max(rows['reserve'])),'limits':'Line fit only; exact attachment station, deck edge/ground and existing group topology require separate receiver audit.'};print(pub);(R/'cd-straight-guard-line-fit-public.json').write_text(json.dumps(pub,indent=2))
