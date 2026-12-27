"""Fit a visually constrained rear face for the dark-blue service cart seen through five
calibrated training photos. Small static fixture, not a replica of vehicle engineering.
Source-only manual corners, ground height from actual current deck audit."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-vendor-fixtures-1954';D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');fit=json.load(open(O/'vendor-landmark-fit-public.json'))
f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
origin=np.array([185.,500.]);t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618])
# Rear panel top left, top right, lower panel centre including ambiguous wheel/body border.
rows={56:[[135,356],[175,355],[155,390]],59:[[191,340],[216,339],[204,363]],62:[[248,330],[268,329],[257.5,348]],65:[[307,326],[321,326],[314,339]],68:[[298,330],[311,330],[304,340]]}
def project(P,i):
 v=np.asarray(P)-D['C'][i];z=v@f;return np.array([419.5+432*(v@r)/z,299.5-432*(v@u)/z])
ground=-2.74
def model(p):
 q,d,width,height,angle=p;center=origin+q*t+d*n;lr=np.cos(angle)*n+np.sin(angle)*t;along=np.cos(angle)*t-np.sin(angle)*n
 left=center+lr*width/2;right=center-lr*width/2
 P=np.array([[left[0],ground+height,left[1]],[right[0],ground+height,right[1]],[center[0],ground+.12,center[1]]])
 return P,center,lr,along
def solve(ids):
 def fun(p):
  P,*_=model(p);v=[]
  for i in ids:
   for a,b in zip(P,rows[i]):v.extend(project(a,i)-b)
  return [*v,(p[2]-1.72)*1.8,(p[3]-1.73)*1.8,p[4]*.8]
 return least_squares(fun,[-12.05,0.0,1.72,1.73,0],bounds=([-14.5,-1.3,1.05,1.3,-.55],[-9.5,1.3,2.2,2.15,.55]),loss='soft_l1',f_scale=2.7).x
p=solve(rows);P,C,lr,along=model(p);e=[];cv=[]
for i in rows:
 e.extend([np.linalg.norm(project(x,i)-y) for x,y in zip(P,rows[i])]);F,*_=model(solve([j for j in rows if j!=i]));cv.extend([np.linalg.norm(project(x,i)-y) for x,y in zip(F,rows[i])])
out={'limits':'Manually observed training rear-panel corners; ground Y approximately from existing modeled upper deck, verify exact body and wheel ray support. Width, visible height and yaw visual fit, depth/body details inferred. No held-out fit, no source identities or branding.','rows':rows,'rearAnchorXZ':C.tolist(),'groundYApprox':ground,'visibleRearWidthM':float(p[2]),'heightM':float(p[3]),'yawRad':float(p[4]),'acrossLeftXZ':lr.tolist(),'southAlongXZ':along.tolist(),'pointsXYZ':P.tolist(),'trainMedianPx':float(np.median(e)),'leaveOneStationOutMedianPx':float(np.median(cv)),'maxTrainPx':float(max(e)),'inferredLengthM':2.20}
(O/'blue-cart-rear-plane-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
