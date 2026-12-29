"""West-source hedge and bench image marks reprojected to local ground-relative
height planes. These are bounded source-informed hypotheses. Bench identity
associations require cross-view agreement and are not assumed by repetition."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
C={q['row']:q for q in json.load(open(R/'original-corridor-next-west-reference-cameras-private.json'))};A=json.load(open(R/'original-corridor-next-west-annotations-private.json'));D=json.load(open(R/'original-corridor-next-refined-deck-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));center=V[:,15,:];land=V[:,-1,:];tree=cKDTree(center[:,:2]);sides=land-center;sides[:,2]=0.;sides/=np.linalg.norm(sides,axis=1)[:,None]
def project(i,pts,h):
 q=C[i];assert q['part']=='train';cam=B@np.asarray(q['cameraLocalM']);A=np.asarray(q['cameraFrame']);pts=np.asarray(pts);ray=np.c_[(pts-q['principal'])/q['focalPx'],np.ones(len(pts))]@A@B.T
 z=np.full(len(pts),np.median(land[:,2])+h)
 # local ground-relative elevation, extrapolated existing plane, iterate.
 for _ in range(3):
  v=cam+(z-cam[2])[:,None]*ray/ray[:,2,None];_,j=tree.query(v[:,:2]);offset=np.sum((v[:,:2]-land[j,:2])*sides[j,:2],axis=1);slope=(land[j,2]-center[j,2])/np.maximum(np.linalg.norm(land[j,:2]-center[j,:2],axis=1),.01);z=land[j,2]+offset*slope+h
 return v,ss[j],offset
hedge=[];benches=[]
for k,d in A.items():
 i=int(k);v,s,o=project(i,d['hedge'],1.10)
 for w,st,off in zip(v,s,o):
  if ss[0]+1<st<ss[-1]-1 and 0<off<13:hedge.append(dict(row=i,station=float(st),offset=float(off),world=w.tolist()))
 print('hedge',i,np.round(np.c_[s,o],1).tolist(),flush=True)
 for pts in d['benches']:
  v,s,o=project(i,pts,.45);length=float(np.linalg.norm(v[1,:2]-v[0,:2]));st=float(s.mean());off=float(o.mean())
  if 1.8<length<7 and ss[0]+1<st<ss[-1]-1 and -2<off<12:
   benches.append(dict(row=i,station=st,offset=off,length=length,world=v.tolist()))
 print('bench',i,[(round(q['station'],1),round(q['offset'],1),round(q['length'],1))for q in benches if q['row']==i],flush=True)
(R/'original-corridor-next-west-projected-features-private.json').write_text(json.dumps(dict(hedge=hedge,benches=benches,limits='Source training marks reprojected at inferred hedge top 1.1m and bench top .45m, not independently triangulated.'),indent=2))
