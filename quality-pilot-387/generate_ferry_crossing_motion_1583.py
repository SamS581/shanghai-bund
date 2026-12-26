"""Virtual daytime Dongjin movement along OSM mapped service line.
Not measured vessel GPS, navigation instructions or operating maneuvers.
Preserve endpoints, physically plausible speed limit and local passenger
transform; boarding gates remain unverified/disabled until moored."""
import json,numpy as np
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'dongjin-crossing-motion-1583';D.mkdir(exist_ok=True);G=json.load(open(P/'journey-map-plan-1493-public.json'));route=next(q for q in G['ferryServices']if q['relationId']=='18785740');p=np.array(route['mappedWays'][0]['polylineXZ']);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];x=PchipInterpolator(s,p[:,0]);z=PchipInterpolator(s,p[:,1]);u=np.linspace(0,s[-1],int(np.ceil(s[-1]*4))+1);xy=np.stack([x(u),z(u)],1);arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
# Compare against densely sampled original mapped line; smooth candidate
# never claimed actual GPS route. If deviation too high, choose original.
orig=[]
for a,b in zip(p[:-1],p[1:]):orig.extend(np.linspace(a,b,max(2,int(np.linalg.norm(b-a)*2))))
tree=cKDTree(np.array(orig));dev=tree.query(xy)[0];use=bool(dev.max()<9)
if not use:xy=np.stack([np.interp(u,s,p[:,0]),np.interp(u,s,p[:,1])],1);arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))];dev=tree.query(xy)[0]
L=float(arc[-1]);maxspeed=7.6*.514444;accel=.22
# Symmetric acceleration/deceleration, speed capped by published
# service speed; travel time approximate, no timetable claim.
speed=np.minimum(maxspeed,np.sqrt(np.maximum(0,2*accel*np.minimum(arc,L-arc))));dt=np.diff(arc)/np.maximum((speed[:-1]+speed[1:])/2,.08);time=np.r_[0,np.cumsum(dt)]
ts=np.arange(0,time[-1],1.);ts=np.r_[ts,time[-1]];dist=np.interp(ts,time,arc);XZ=np.stack([np.interp(dist,arc,xy[:,0]),np.interp(dist,arc,xy[:,1])],1);fwd=np.gradient(XZ,axis=0);fwd/=np.maximum(np.linalg.norm(fwd,axis=1,keepdims=True),1e-8)
# Ferry11 local +X is aft (boarding door), bow -X. Proper rotation
# in shared X-east,Y-up,Z-south frame; passenger local offset carries.
localX=-fwd;localZ=np.stack([-localX[:,1],localX[:,0]],1);det=localX[:,0]*localZ[:,1]-localX[:,1]*localZ[:,0]
assert np.max(abs(det-1))<1e-7 and np.all(np.diff(dist)>=-1e-8) and np.linalg.norm(XZ[0]-p[0])<1e-6 and np.linalg.norm(XZ[-1]-p[-1])<1e-6
rep={'serviceRelationId':route['relationId'],'mappedSource':route['source'],'mappedLengthM':float(s[-1]),'smoothedCandidateLengthM':L,'maxCandidateDeviationFromMappedLineM':float(dev.max()),'usedShapePreservingSpline':use,'speedLimitKnots':7.6,'candidateTravelDurationSeconds':float(time[-1]),'animationSampleCount':len(ts),'startXZ':XZ[0].tolist(),'endXZ':XZ[-1].tolist(),'maxRotationDetResidual':float(np.max(abs(det-1))),'pathSamples':[{'t':float(t),'distanceM':float(d),'originXZ':a.tolist(),'localXDirectionXZ':b.tolist(),'localZDirectionXZ':c.tolist(),'gateOpen':False}for t,d,a,b,c in zip(ts,dist,XZ,localX,localZ)],'limits':'Virtual pose interpolation from mapped service relation, not GPS measured track, vessel assignment, docking maneuvers or operational timetable. Gate closed on crossing. Actual boarding/cargo/collision not verified. Ferry11 documented daytime variant only; do not imply night service.'}
(D/'dongjin-motion-1583-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k!='pathSamples'},flush=True)
