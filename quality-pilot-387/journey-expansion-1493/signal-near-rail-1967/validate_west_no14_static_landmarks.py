"""Independent source landmarks compare frozen triangulation and nearest prior
native vertex proxy; no reconstruction or camera adjustment."""
from pathlib import Path
import json,hashlib,numpy as np
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
f=P/'west-no14-static-landmarks-frozen-private.json';D=json.load(f.open());M=json.load((P/'west-no14-landmarks-held-private.json').open());assert hashlib.sha256(f.read_bytes()).hexdigest()==M['frozenSHA']
C={q['row']:q for q in json.load((P/'west-no14-heritage-holdout-cameras-private.json').open())}
def project(c,W):
 O=B@np.array(c['cameraLocalM']);v=(W-O)@np.array(c['nativeFrame']).T
 return np.array(c['principal'])+c['focal']*v[:2]/v[2]
out=[];gate=D['heldGates']
for q in D['landmarks']:
 marks=M['targets'][q['name']];e=[];old=[]
 for k,m in marks.items():
  c=C[int(k)];assert c['role']=='holdout';e.append(float(np.linalg.norm(project(c,np.asarray(q['point']))-m)*650/c['focal']));old.append(float(np.linalg.norm(project(c,np.asarray(q['nearestNativePoint']))-m)*650/c['focal']))
 passed=len(e)>=gate['minimumIndependentViews'] and np.median(e)<=gate['median650Max'] and np.percentile(e,90)<=gate['p90650Max'] and max(e)<=gate['max650Max']
 out.append(dict(name=q['name'],heldErrors=e,priorNearestVertexErrors=old,heldMedian=float(np.median(e)),heldP90=float(np.percentile(e,90)),priorMedian=float(np.median(old)),passed=bool(passed)));print(q['name'],np.round(e,2),np.round(old,2),passed)
(P/'west-no14-static-landmarks-held-validation-private.json').write_text(json.dumps(out,indent=2))
