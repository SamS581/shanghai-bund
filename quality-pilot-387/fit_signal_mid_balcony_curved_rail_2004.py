"""Triangulate actual repeated upper guard rail's curved recess and stone curb
from separately calibrated original photographs. Fit only designated training
marks; reserve marks independent. Report residual limitations, no invented
geometry when correspondence fails."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(x['row']):x for x in json.loads((R/'mid-balcony-angled-stair-source-camera-private.json').read_text())};marks=json.loads((R/'mid-balcony-angled-rail-marks-private.json').read_text())
def project(P,i):
 q=cal[i];A=np.asarray(q['cameraFrame']);uv=A@(P-C[i]);return np.asarray(q['principal'])+q['focalPx']*uv[:2]/uv[2]
def ray(i,p):
 q=cal[i];A=np.asarray(q['cameraFrame']);uv=(np.asarray(p)*1.5-np.asarray(q['principal']))/q['focalPx'];v=A.T@np.r_[uv,1.];return v/np.linalg.norm(v)
rep={}
for name,mm in marks['training'].items():
 iids=[int(i) for i in mm];pix=np.array(list(mm.values()))*1.5;dirs=[ray(i,mm[str(i)]) for i in iids];M=[np.eye(3)-np.outer(v,v)for v in dirs];p0=np.linalg.lstsq(np.sum(M,0),np.sum([m@C[i]for m,i in zip(M,iids)],0),rcond=None)[0]
 def resid(P):return np.concatenate([project(P,i)-p for i,p in zip(iids,pix)])
 fit=least_squares(resid,p0,loss='soft_l1',f_scale=3.)
 err=np.linalg.norm(resid(fit.x).reshape(-1,2),axis=1)
 rep[name]={'point':fit.x.tolist(),'rows':iids,'nativeResidualPx':err.tolist(),'medianPx':float(np.median(err)),'positiveDepth':all((np.array(cal[i]['cameraFrame'])@(fit.x-C[i]))[2]>0 for i in iids)}
 print(name,np.round(fit.x,2),np.round(err,2),flush=True)
(R/'mid-balcony-curved-rail-fit-private.json').write_text(json.dumps(rep,indent=2))
