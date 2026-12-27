"""Source-only fit of visible main historic façade corner/cornice, with weakly observed lower sill."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-south-historic-body-1906';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']}
marks={'mainTopCorner':{73:[920,230],75:[961,207],77:[985,190],79:[1042,155]},'mainLowerSillCorner':{75:[970,278],77:[998,257]},'leftWallBandNear':{71:[796,342],73:[816,313],75:[843,300],77:[854,287]}}
# Left wall band point is tentative, not yet assumed same architectural feature.
def frame(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q
def ray(i,xy):
 C,f,r,u,q=frame(i);d=f+(xy[0]-(q['W']-1)/2)*r/q['F']-(xy[1]-(q['H']-1)/2)*u/q['F'];return C,d/np.linalg.norm(d)
def proj(i,X):
 C,f,r,u,q=frame(i);d=X-C;z=d@f;return np.array([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z])
out={}
for name,obs in marks.items():
 assert all(cams[i]['role']=='training'for i in obs);A=[];B=[]
 for i,xy in obs.items():
  C,d=ray(i,xy);M=np.eye(3)-np.outer(d,d);A.append(M);B.append(M@C)
 x=np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0]
 def r(X):return np.concatenate([proj(i,X)-xy for i,xy in obs.items()])
 f=least_squares(r,x,loss='soft_l1',f_scale=2.5);err=np.linalg.norm(r(f.x).reshape(-1,2),axis=1)
 out[name]={'XYZ':f.x.tolist(),'rows':list(obs),'errors':err.tolist(),'medianPx':float(np.median(err)),'limits':'Candidate only; two-ray or occluded point weak.'};print(name,out[name])
(O/'body-landmarks-public.json').write_text(json.dumps({'limits':'Manual marks training only, unverified correspondence; lower sill two rays and left point tentative.','marks':marks,'fits':out},indent=2))
