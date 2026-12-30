"""Fit actual source static crossing lines from multiview calibrated training traces.
No public map transform changed, no source depth or grade invented."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);M=json.load((P/'west-road-crosswalk-edge-traces-train-private.json').open());assert M['role']=='train';C={q['row']:q for q in json.load((P/'west-road-crosswalk-train-cameras-private.json').open())}
def project(c,W):
 O=B@np.array(c['cameraLocalM']);v=(W-O)@np.array(c['nativeFrame']).T;return np.array(c['principal'])+c['focal']*v[:,:2]/v[:,2:]
def fit(name,marks):
 # Each observed image edge defines an interpretation plane. Fit line direction
 # by plane-system SVD and a point on line, then robust reprojection update.
 normals=[];ds=[]
 for k,v in marks.items():
  c=C[int(k)];O=B@np.array(c['cameraLocalM']);A=np.array(c['nativeFrame']);p=np.asarray(v)
  _,_,vt=np.linalg.svd(p-p.mean(0));d=vt[0];a,b=p.mean(0)-d*100,p.mean(0)+d*100
  ray=lambda x: np.array([(x[0]-c['principal'][0])/c['focal'],(x[1]-c['principal'][1])/c['focal'],1.])@A
  n=np.cross(ray(a),ray(b));n/=np.linalg.norm(n);normals.append(n);ds.append(n@O)
 N=np.array(normals);_,sing,vt=np.linalg.svd(N);u=vt[-1];q=np.linalg.lstsq(np.vstack([N,u]),np.r_[ds,0.],rcond=None)[0]
 if name=='leftEdge':
  # Crossing transverse to public road, no hard constraint; initialize near source.
  if u[0]<0:u=-u
  # Fix arbitrary line coordinate at x=-35 for fit stability.
  q=q+u*(-35-q[0])/u[0]
  def line(x):return np.array([-35,x[0],x[1]]),np.array([1,x[2],x[3]])
  x0=[q[1],q[2],u[1]/u[0],u[2]/u[0]];lower=[-150,-15,-.8,-.3];upper=[0,2,.8,.3]
 else:
  if u[1]<0:u=-u
  q=q+u*(-75-q[1])/u[1]
  def line(x):return np.array([x[0],-75,x[1]]),np.array([x[2],1,x[3]])
  x0=[q[0],q[2],u[0]/u[1],u[2]/u[1]];lower=[-65,-15,-.8,-.3];upper=[-10,2,.8,.3]
 def residual(x,full=False):
  q,d=line(x);out=[];rows=[]
  for k,v in marks.items():
   c=C[int(k)];a,b=project(c,np.array([q-d*40,q+d*40]));e=b-a;e/=np.linalg.norm(e);n=np.array([-e[1],e[0]])
   es=(np.asarray(v)-a)@n;out.extend(es);rows.append(dict(row=k,median=float(np.median(abs(es))),max=float(max(abs(es)))))
  return rows if full else np.array(out)
 x0=np.clip(x0,np.array(lower)+1e-4,np.array(upper)-1e-4);sol=least_squares(residual,x0,bounds=(lower,upper),loss='soft_l1',f_scale=5,max_nfev=100);q,d=line(sol.x);e=abs(residual(sol.x));pass_=np.median(e)<=5 and np.percentile(e,90)<=10 and max(v['median']for v in residual(sol.x,True))<=12
 return dict(name=name,lineOrigin=q.tolist(),lineDirection=d.tolist(),trainMedian=float(np.median(e)),p90=float(np.percentile(e,90)),max=float(max(e)),perView=residual(sol.x,True),passTrain=bool(pass_),traceCount=len(e),conditioning=sing.tolist(),bounds=[lower,upper])
out=[fit(k,v)for k,v in M.items()if k in ('leftEdge','nearPaintEnd')]
for r in out:print(r['name'],r['lineOrigin'],r['lineDirection'],r['trainMedian'],r['p90'],r['passTrain'],[(x['row'],round(x['median'],1))for x in r['perView']])
(P/'west-road-crosswalk-edge-fit-private.json').write_text(json.dumps(out,indent=2))
