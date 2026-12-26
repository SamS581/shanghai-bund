"""Analytic single-candidate ray checks; does not test full scene or photorealism."""
import json,numpy as np
from pathlib import Path
D=Path(__file__).parent
m=np.load(D/'shanghai-118f-single-skin-mesh.npz');v=m['vertices'].astype(float);f=m['triangles'];mid=m['material_ids']
nav=np.load(D/'shanghai-118f-nav-candidate.npz');P=nav['outer_boundary'];I=nav['inner_boundary'];Y=float(nav['walk_floor_y'])
T=v[f]; A=T[:,0]; E1=T[:,1]-A; E2=T[:,2]-A
def first(origin,direction,skip=()):
  d=np.asarray(direction);d=d/np.linalg.norm(d)
  h=np.cross(d,E2);a=np.einsum('ij,ij->i',E1,h); ok=np.abs(a)>1e-9
  with np.errstate(divide='ignore',invalid='ignore'):
    s=origin-A;u=np.einsum('ij,ij->i',s,h)/a;q=np.cross(s,E1);w=np.einsum('ij,j->i',q,d)/a;t=np.einsum('ij,ij->i',E2,q)/a
  ok &= (u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)&(t>1e-5)& ~np.isin(mid,skip)
  if not ok.any():return None,None
  t[~ok]=np.inf;k=np.argmin(t);return int(mid[k]),float(t[k])
def pos(xz,y):return np.array([xz[0],y,xz[1]])
def report(x):
  from collections import Counter
  return {str(k):v for k,v in Counter(x).items()}
centerline=[];floor=[];view=[];afterGlass=[];downward=[]
for i in range(len(P)):
  j=(i+1)%len(P);p=(P[i]+P[j])/2;inn=(I[i]+I[j])/2;d=p-inn;d/=np.linalg.norm(d)
  for dist in [.95,3.5,6.7]:
    eye=pos(p-d*dist,Y+1.65); floor.append(first(eye,[0,-1,0])[0])
  eye=pos(p-d*.95,Y+1.65)
  view.append(first(eye,pos(d,0))[0])
  afterGlass.append(first(eye,pos(d,0),skip=(4,))[0])
  downward.append(first(eye,pos(d,-.4))[0])
r={'floorRays':len(floor),'floorFirstHitMaterialCounts':report(floor),'windowMidpointRays':len(view),'windowFirstHitMaterialCounts':report(view),'transparentGlazingIgnoredFirstHitCounts':report(afterGlass),'downwardWindowMidpointRays':len(downward),'downwardFirstHitMaterialCounts':report(downward),'limits':'Candidate geometry only. Material IDs not actual optical ray transport. Retained city/host geometry not tested. Different old/new station sets, no direct comparative visibility claim.'}
(D/'candidate-ray-audit-public.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
