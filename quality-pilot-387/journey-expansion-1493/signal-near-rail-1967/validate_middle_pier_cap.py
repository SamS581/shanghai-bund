"""Validate frozen cap fit using independently marked actual whole-photo held
corners; occluded views are not counted as successes."""
import json,numpy as np,hashlib
from pathlib import Path
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);f=P/'middle-pier-cap-frozen-private.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='174754a85593c1f2ba03205b5bea07500f0a3ceae48695a93ec92dceb2ca5923';D=json.load(f.open());assert D['passTraining'];C=json.load((P/'middle-pier-target-holdout-cameras-private.json').open());M=json.load((P/'middle-pier-cap-held-marks-private.json').open());rows=[];allerr=[]
for c in C:
 assert c['role']=='holdout';O=B@np.array(c['cameraLocalM']);A=np.array(c['nativeFrame']);v=M[str(c['row'])];errs=[];records=[]
 for k,x in v['marks'].items():
  q=np.array(D['corners'][k]);a=(q-O)@A.T;uv=np.array(c['principal'])+c['focal']*a[:2]/a[2];err=float(np.linalg.norm(uv-np.array(x)));errs.append(err);records.append(dict(corner=k,observed=x,projected=uv.tolist(),errorPx=err))
 allerr.extend(errs);rows.append(dict(row=c['row'],count=len(errs),medianPx=float(np.median(errs))if errs else None,records=records,visibility=v['visibility']));print(rows[-1])
g=D['gate'];eligible=[r for r in rows if r['count']>=g['minHeldCornersPerView']];passed=len(eligible)>=g['minHeldViews']and np.median(allerr)<=g['maxHeldMedianPx']and all(r['medianPx']<=g['maxHeldPerViewMedianPx']for r in eligible);out=dict(rows=rows,eligibleViews=len(eligible),pooledMedianPx=float(np.median(allerr))if allerr else None,passed=bool(passed),limits='Occluded source views not counted; no threshold/geometry change after held access. No native change or actual render.');(P/'middle-pier-cap-held-validation-private.json').write_text(json.dumps(out,indent=2));print(out['eligibleViews'],out['pooledMedianPx'],out['passed'])
