"""Approximate repeated visual crane silhouettes from manually selected training views.
Decorative roof lines only, no structural/mechanical or operational design. No reserve fit."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-construction-1951';G=json.load(open(O/'construction-tower-volume-public.json'));D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');L=np.array(G['frontLeftXYZ']);S=np.array(G['sideXYZ']);N=np.array(G['inwardXYZ']);w=G['widthM'];depth=G['inferredDepthM']
f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
# Approximate visual landmarks, x/y in 840x600: tall upright top, visible
# diagonal jib far-left tip, lower left upright top. Soft/partly obscured photos omitted.
rows={47:[[798,228],[777,228],[786,237]],53:[[793,230],[773,230],[780,239]],56:[[789,230],[768,230],[778,239]],62:[[783,232],[761,231],[772,242]],65:[[780,231],[758,232],[768,241]],68:[[777,233],[754,233],[764,243]]}
def project(P,i):
 v=np.asarray(P)-D['C'][i];z=v@f;return np.array([419.5+432*(v@r)/z,299.5-432*(v@u)/z])
def parts(p):
 fr,dr,h,reach,rise,fl,dl,hl=p
 rootR=L+S*fr*w+N*dr*depth;rootL=L+S*fl*w+N*dl*depth
 topR=rootR+[0,h,0];topL=rootL+[0,hl,0];pivotR=rootR+[0,h*.54,0];tip=pivotR-S*reach+[0,rise,0]
 return rootR,topR,pivotR,tip,rootL,topL
def fit(ids):
 def fun(p):
  a,b,c,d,e,g=parts(p);v=[]
  for i in ids:
   for x,y in zip([b,d,g],rows[i]):v.extend(project(x,i)-y)
  return [*v,(p[1]-.4)*1.0,(p[6]-.4)*1.0,(p[3]-58)/30,(p[0]-.85)*.5,(p[5]-.32)*.4]
 return least_squares(fun,[.82,.4,58,65,30,.34,.4,26],bounds=([.5,.05,28,25,12,.05,.05,12],[.98,.95,90,95,55,.6,.95,55]),loss='soft_l1',f_scale=1.7).x
p=fit(rows);pts=parts(p);errs=[];cv=[]
for i in rows:
 for a,b in zip([pts[1],pts[3],pts[5]],rows[i]):errs.append(float(np.linalg.norm(project(a,i)-b)))
 q=parts(fit([j for j in rows if j!=i]))
 for a,b in zip([q[1],q[3],q[5]],rows[i]):cv.append(float(np.linalg.norm(project(a,i)-b)))
rep={'limits':'Visual silhouette landmarks in six soft training photos. Root footprint constrained to inferred roof geometry; points are approximations, not actual crane design or dimensions. No reserve image used.','rows':rows,'visualPoints':dict(zip(['rightRoot','rightTop','rightJibPivot','rightJibTip','leftRoot','leftTop'],[x.tolist() for x in pts])),'trainMedianPx':float(np.median(errs)),'leaveOneStationOutMedianPx':float(np.median(cv)),'maxPx':float(max(errs))}
(O/'construction-roof-silhouettes-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
