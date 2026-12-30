"""Independent frozen stationary warm globe source geometry check."""
import json,hashlib,numpy as np
from pathlib import Path
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);f=P/'west-no14-street-lamps-frozen-private.json';D=json.load(f.open());M=json.load((P/'west-no14-street-lamp-held-marks-private.json').open());assert hashlib.sha256(f.read_bytes()).hexdigest()==M['frozenSHA']
C={q['row']:q for q in json.load((P/'west-no14-heritage-holdout-cameras-private.json').open())};g=D['heldGates'];out=[]
for q in D['lamps']:
 errors=[];points=[]
 for k,m in M['targets'][q['name']].items():
  c=C[int(k)];assert c['role']=='holdout';O=B@np.array(c['cameraLocalM']);v=(np.array(q['point'])-O)@np.array(c['nativeFrame']).T;uv=np.array(c['principal'])+c['focal']*v[:2]/v[2];errors.append(float(np.linalg.norm(uv-m)*650/c['focal']));points.append(dict(row=k,observed=m,predicted=uv.tolist()))
 passed=q['passTrain'] and len(errors)>=g['minIndependentViews'] and np.median(errors)<=g['median650Max'] and np.percentile(errors,90)<=g['p90650Max'] and max(errors)<=g['max650Max']
 rec=dict(name=q['name'],heldMedian650=float(np.median(errors)),heldP90650=float(np.percentile(errors,90)),heldMax650=float(max(errors)),passHeld=bool(passed),sourceMarks=points);out.append(rec);print(q['name'],np.round(errors,2),passed)
(P/'west-no14-street-lamps-held-validation-private.json').write_text(json.dumps(out,indent=2))
