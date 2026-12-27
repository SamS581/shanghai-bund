"""Approximate two distinct portable lit vendor cabinets beside the canopy from
multiple training images. Visual-only fixtures; test actual ground and reject weak fits."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-vendor-fixtures-1954';D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')
f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
origin=np.array([185.,500.]);t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618]);ground=-2.78
obs={'tallYellow':{56:[[392,378],[389,437]],59:[[339,343],[339,372]],62:[[368,337],[368,350]],65:[[402,330],[402,341]],68:[[376,332],[376,343]]},'nearYellow':{56:[[429,403],[430,454]],59:[[346,352],[349,372]],62:[[376,340],[376,354]],65:[[406,332],[406,341]],68:[[381,334],[381,344]]}}
def project(p,i):
 v=np.asarray(p)-D['C'][i];z=v@f;return np.array([419.5+432*v@r/z,299.5-432*v@u/z])
def points(p):
 q,d,h=p;C=origin+q*t+d*n;return np.array([[C[0],ground+h,C[1]],[C[0],ground+.10,C[1]]]),C
def solve(rows,ids):
 def fun(p):
  P,C=points(p);v=[]
  for i in ids:
   for k in range(2):v.extend((project(P[k],i)-rows[i][k])*(1.0 if k==0 else .55))
  return [*v,(p[2]-1.65)*1.4]
 return least_squares(fun,[-1,-9,1.65],bounds=([-9,-12.5,1.05],[5,-7,2.1]),loss='soft_l1',f_scale=3.0).x
out={}
for name,ro in obs.items():
 p=solve(ro,ro);P,C=points(p);e=[];cv=[]
 for i in ro:
  e.extend([np.linalg.norm(project(P[k],i)-ro[i][k])for k in range(2)])
  Q,_=points(solve(ro,[j for j in ro if j!=i]));cv.extend([np.linalg.norm(project(Q[k],i)-ro[i][k])for k in range(2)])
 out[name]={'centerXZ':C.tolist(),'q':float(p[0]),'across':float(p[1]),'heightM':float(p[2]),'worldPoints':P.tolist(),'trainMedianPx':float(np.median(e)),'cvMedianPx':float(np.median(cv)),'trainPx':list(map(float,e)),'crossValidationPx':list(map(float,cv))}
rep={'limits':'Manual training color/display-top and approximate floor support picks. Partial occlusion and adjacent stands may not match, reject weak CV. Heights, widths, hidden geometry approximate; no branding or identity. Ground from current upper-deck model, verify real support.','input':obs,'fits':out}
(O/'yellow-cabinet-fit-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(out,indent=2))
