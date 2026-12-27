"""Fit a bounded, source-aligned visual tower mass. Visible face from 8 calibrated
training views; side depth/rotation regularized, not physically surveyed. Reserve excluded."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-construction-1951';d=json.load(open(O/'construction-tower-fit-public.json'));D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');a=d['constrainedVerticalVisibleFace'];C=np.array(a['centerXYZ']);side=np.array(a['faceSideXYZ']);normal=np.array(a['normalXYZ'])
f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
rows={int(k):v for k,v in d['observations'].items()}
# Outer silhouette beyond initially fitted front face, approximate from training only.
# y values top edge near back/side, lower transition base of visible tower.
right={47:[804.0,244.5,297.5],50:[801,244.5,298],53:[798.5,245.5,299],56:[795.0,245.5,299],59:[791.5,246.5,300],62:[789,246.5,300],65:[786.5,246.0,301],68:[783.5,247.5,301]}
def project(P,i):
 v=np.asarray(P)-D['C'][i];z=v@f
 return np.array([419.5+432*(v@r)/z,299.5-432*(v@u)/z])
def verts(p):
 c=np.array(p[:3]);w,h,ang,dep,base=p[3:];cs=np.cos(ang);sn=np.sin(ang)
 # Rotation makes receding right wall visible; orientation is not surveyed.
 S=cs*side-sn*normal;N=sn*side+cs*normal
 l=c-S*w/2;rr=c+S*w/2;far=rr+N*dep;bk=c-[0,h,0];bot=c.copy();bot[1]=base
 return l,rr,bk,far,bot,S,N
def solve(ids):
 def fun(p):
  l,rr,bk,far,bot,_,_=verts(p)
  vals=[]
  for i in ids:
   for q,t in zip((l,rr,bk,far),[*rows[i],right[i][:2]]):vals.extend(project(q,i)-t)
   vals.append((project(bot,i)[1]-right[i][2])*.65)
  # weak priors: known view-conditioned face, visually plausible single volume.
  vals.extend([(p[5]-.35)*.8,(p[6]-37)/25,(p[3]-52)/25,(p[1]-C[1])/70])
  return np.asarray(vals)
 # p center x/y/z, face width, roof→band, angle radians, depth, lower-visible y
 start=[*C,a['widthM'],a['roofToCladdingBreakM'],.35,40,34]
 lo=[C[0]-300,160,C[2]-500,30,65,.12,15,-5];hi=[C[0]+300,350,C[2]+500,90,200,.85,75,100]
 return least_squares(fun,start,bounds=(lo,hi),loss='soft_l1',f_scale=1.3).x
p=solve(rows);l,rr,bk,far,bot,S,N=verts(p)
e=[];cv=[]
for i in rows:
 for q,t in zip((l,rr,bk,far),[*rows[i],right[i][:2]]):e.append(float(np.linalg.norm(project(q,i)-t)))
 pp=solve([j for j in rows if j!=i]);a1,b1,c1,d1,*_=verts(pp)
 for q,t in zip((a1,b1,c1,d1),[*rows[i],right[i][:2]]):cv.append(float(np.linalg.norm(project(q,i)-t)))
out={'limits':'Eight calibrated dusk training camera images; manually picked visible roof and cladding transitions. A regularized box provides a visual fit; depth/orientation and hidden ground not independently measured. Lower visible base and roof edges approximate. No reserve57 fit. Not a surveyed identity.','trainRows':list(rows),'additionalOuterRightAndLowerY':right,'centerXYZ':p[:3].tolist(),'widthM':float(p[3]),'roofToCladdingBreakM':float(p[4]),'angleRad':float(p[5]),'inferredDepthM':float(p[6]),'lowerVisibleY':float(p[7]),'sideXYZ':S.tolist(),'inwardXYZ':N.tolist(),'frontLeftXYZ':l.tolist(),'frontRightXYZ':rr.tolist(),'farRightXYZ':far.tolist(),'trainMedianPx':float(np.median(e)),'leaveOneStationOutMedianPx':float(np.median(cv)),'maxTrainPx':float(max(e))}
(O/'construction-tower-volume-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
