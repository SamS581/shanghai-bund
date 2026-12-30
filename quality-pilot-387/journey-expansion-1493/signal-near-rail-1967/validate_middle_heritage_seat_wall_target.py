"""Strict independently traced source held line support, no optimization."""
from pathlib import Path
import hashlib,json,numpy as np
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
f=P/'nearfield-seat-wall-frozen-fit-private.json';D=json.load(f.open());M=json.load((P/'nearfield-seat-wall-target-held-marks-private.json').open());assert M['frozenFitSha256']==hashlib.sha256(f.read_bytes()).hexdigest()
C={q['row']:q for q in json.load((P/'nearfield-wall-target-held-cameras-private.json').open())};q=np.array(D['lineOrigin']);u=np.array(D['lineDirection']);h=D['height'];lo,hi=D['supportRange'];normal=np.cross(u,[0,0,1]);normal/=np.linalg.norm(normal)
def project(c,ww):
 o=B@np.array(c['cameraLocalM']);v=(ww-o)@np.array(c['nativeFrame']).T
 return np.array(c['principal'])+c['focal']*v[:,:2]/v[:,2:]
res=[];rows=[]
for k,marks in M['rows'].items():
 c=C[int(k)];assert c['role']=='holdout';O=B@np.array(c['cameraLocalM']);A=np.array(c['nativeFrame']);errs=[];kept=[]
 for name,pts in marks.items():
  q0=q.copy();q0[2]+=h if name=='top' else 0
  a,b=project(c,np.array([q0-u*35,q0+u*35]));line=b-a;line/=np.linalg.norm(line);n=np.array([-line[1],line[0]])
  for xy in pts:
   ray=np.array([(xy[0]-c['principal'][0])/c['focal'],(xy[1]-c['principal'][1])/c['focal'],1.])@A;lam=((q-O)@normal)/(ray@normal);pos=O+lam*ray;s=(pos[:2]-q[:2])@u[:2]
   if not lo<=s<=hi or lam<=0:continue
   e=float(abs((np.array(xy)-a)@n));errs.append(e);kept.append(dict(type=name,s=float(s),error=e))
 if len(errs)>=4:
  res.extend(errs);rows.append(dict(row=k,n=len(errs),median=float(np.median(errs)),p90=float(np.percentile(errs,90)),points=kept))
g=D['heldGates'];passed=len(rows)>=g['minimumSupportViews'] and np.median(res)<=g['medianMaxPx'] and np.percentile(res,90)<=g['p90MaxPx'] and max(x['median']for x in rows)<=g['perViewMedianMaxPx']
out=dict(views=rows,total=len(res),median=float(np.median(res))if res else None,p90=float(np.percentile(res,90))if res else None,passed=bool(passed),limits='Only exact frozen wall span, independent exposed static traces, no wall depth or texture claim.')
print({k:v for k,v in out.items()if k!='views'});print([(a['row'],a['n'],round(a['median'],2),round(a['p90'],2))for a in rows]);(P/'nearfield-seat-wall-target-held-validation-private.json').write_text(json.dumps(out,indent=2))
