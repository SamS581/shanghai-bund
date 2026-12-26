"""Optional bounded 18m land footway: endpoint datum interpolation HYPOTHESIS.
No actual measured intermediate grade, no extension of shoreline/seawall.
"""
from pathlib import Path
import json, numpy as np
from scipy.ndimage import gaussian_filter1d
OUT=Path(__file__).resolve().parent; BR=OUT.parent/'dongchang-elevated-passage-candidate'; src=(BR/'build.py').read_text().split('# Actual mapped OSM chain')[0]
old=__file__;__file__=str(BR/'build.py');exec(compile(src,'existing_mesh_and_map_definitions','exec'));__file__=old;OUT=Path(__file__).resolve().parent
F=OUT.parent/'pudong-fudu-waterfront-ground-candidate'
a=np.load(F/'lower-platform-navigation-samples.npz');b=np.load(OUT/'source-linked-route-centerline.npz')
p=a['sourceRouteXZ'];s=a['sourceRouteStation'];L=float(a['intervals'][0,0]);assert L==18.
r=json.load(open(F/'fudu-waterfront-ground-public.json'))
prior=r['disconnectedIntervals'][0]; ring=np.array(prior['clipLegacyTerrainPolygonXZ']);center=np.array(prior['footwayCenterlineXZ'])[0]
S=np.linspace(0,L,181);p0=np.column_stack([np.interp(S,s,p[:,i])for i in range(2)])
# Smooth on extended tangents, then pin endpoint position and tangents.
bn,bt=perp(b['xz'])
landward=ring[-1]-ring[0];landward/=np.linalg.norm(landward)
startT=-bt[0];endT=np.array([landward[1],-landward[0]])
if endT@(p0[-1]-p0[-2])<0:endT=-endT
# Source map contains abrupt short junction dogleg, radius-sensitive smoothing.
# Use 1.15m Gaussian and exact endpoint correction preserving derivative.
from scipy.interpolate import CubicSpline
pad=np.arange(1,61)*.1
padded=np.r_[p0[0]-pad[::-1,None]*startT,p0,p0[-1]+pad[:,None]*endT]
for sigma in (1.65,1.4,1.9,2.2,2.5):
 q0=gaussian_filter1d(padded,sigma/.1,axis=0,mode='nearest')[len(pad):-len(pad)]
 # Smooth Hermite correction of point position and tangent over endpoint 3m.
 q=q0.copy()
 for endpoint,sign,t0 in ((0,1,startT),(-1,-1,endT)):
  distance=S if sign==1 else L-S;v=np.clip(distance/5.,0,1)
  A=2*v**3-3*v**2+1;B=v**3-2*v**2+v
  der=(q0[1]-q0[0])/.1 if sign==1 else (q0[-1]-q0[-2])/.1
  q+=A[:,None]*(p0[endpoint]-q0[endpoint])+B[:,None]*5*(sign*(t0-der))
 spline=CubicSpline(S,q,axis=0,bc_type=((1,startT),(1,endT)))
 d=spline(S,1);tangent=d/np.linalg.norm(d,axis=1)[:,None];normal=np.column_stack([-tangent[:,1],tangent[:,0]])
 W=2.7;aa=q-normal*W/2;bb=q+normal*W/2
 Q0=np.stack([aa[:-1],bb[:-1],bb[1:],aa[1:]],axis=1)
 E0=np.roll(Q0,-1,axis=1)-Q0;F0=np.roll(E0,-1,axis=1);C0=E0[:,:,0]*F0[:,:,1]-E0[:,:,1]*F0[:,:,0]
 ok=((C0>=-1e-8).all(1)|(C0<=1e-8).all(1))
 print('sigma',sigma,'convex',ok.sum(),len(ok),flush=True)
 if ok.all():break
W=2.7;A=q-normal*W/2;B=q+normal*W/2
# Check convex strip, no inversion across acute mapped corners.
def convex(P):
 e=np.roll(P,-1,axis=1)-P;f=np.roll(e,-1,axis=1);C=e[:,:,0]*f[:,:,1]-e[:,:,1]*f[:,:,0]
 return ((C>=-1e-8).all(1)|(C<=1e-8).all(1))
Q=np.stack([A[:-1],B[:-1],B[1:],A[1:]],axis=1)
print('convex',convex(Q).sum(),len(Q),'bad',S[np.flatnonzero(~convex(Q))])
# Smooth sharp centreline turns evenly if needed; actual location deviations reported.
assert convex(Q).all()
# Exact first cross-section with branch opposite heading. Last joins existing
# prior platform's centerline within its much wider cross section.
assert np.linalg.norm(q[0]-b['xz'][0])<1e-6 and np.linalg.norm(q[-1]-center)<1e-6
# All physical traces land, away from mapped adjacent footprints.
def inside(q,p):
 a=q[...,0,None]; c=q[...,1,None]; xx=p[:,0];zz=p[:,1]
 return (np.sum(((zz>c)!=(np.roll(zz,-1)>c))&(a<(np.roll(xx,-1)-xx)*(c-zz)/(np.roll(zz,-1)-zz+1e-17)+xx),axis=-1)%2).astype(bool)
samples=np.concatenate([q,A,B,q-normal*.7,q+normal*.7])
audit={}
for id in ('71118583','964420074','165245202','964420080','964420089'):
 z,_,_=way(id);audit[id]={'inside':int(inside(samples,z).sum()),'samples':len(samples)}
assert all(x['inside']==0 for x in audit.values())
# Straight datum interpolation is explicitly not actual as-built grade.
Y0=float(b['Y'][0]);Y1=float(a['candidateY']);actualArc=cumulative(q);y=Y0+(Y1-Y0)*actualArc/actualArc[-1]
m=Mesh()
v=np.stack([np.stack([A,B,B,A],axis=1)[:,:,0],np.stack([y,y,y-.2,y-.2],axis=1),np.stack([A,B,B,A],axis=1)[:,:,1]],axis=-1).reshape(-1,3)
faces=[(3,2,1,0)];mats=[11]
for j in range(len(q)-1):
 k=4*j
 for i in range(4):
  ii=(i+1)%4;faces.append((k+i,k+ii,k+ii+4,k+i+4));mats.append(1 if i==0 else 11)
k=(len(q)-1)*4;faces.append((k,k+1,k+2,k+3));mats.append(11)
m.add(v,faces,mats,'18m paved stone land approach datum interpolation hypothesis')
stats=m.save(OUT/'lower-18m-datum-transition-unselected.npz')
# End-plane line errors versus original exact branch and platform section.
prevBR=np.array([b['xz'][0]-bn[0]*1.35,b['xz'][0]+bn[0]*1.35])
endA=np.array([ring[0],ring[-1]])
# Verify both endpoints lie in existing physical deck's edge interval.
enderrs=[closest_path(x,endA)[0]for x in [A[-1],B[-1]]]
start_errors=[min(np.linalg.norm(x-prevBR,axis=1))for x in [A[0],B[0]]]
assert max(enderrs)<1e-7 and max(start_errors)<.001,(enderrs,start_errors)
actualDistance=cumulative(q)
grade=np.abs(np.diff(y)/np.diff(actualDistance));dev=np.array([closest_path(x,p)[0]for x in q])
np.savez_compressed(OUT/'lower-18m-datum-transition-centerline.npz',station=S,xz=q,Y=y,normal=normal,clearWidth=np.full(len(S),2.),left=A,right=B)
rep=dict(status='unselected 18m nominal grade interpolation on exact mapped land footway; do not claim real grade or public accessibility',
 sourceWay='964420092',map='© OpenStreetMap contributors ODbL1.0, highway=footway, surface=paving_stones',
 sourceNode='8920588299',exactPlanLengthM=L,smoothedPhysicalPlanLengthM=float(actualArc[-1]),sourceStartM=5.37,priorLowerPlatformHypothesisM=4.2,sceneStartY=Y0,sceneEndY=Y1,
 linearNominalGradePct=abs(Y1-Y0)/L*100,maxCandidatePhysicalGradePct=float(grade.max()*100),
 candidateWidthM=W,smoothingDeviationMaxM=float(dev.max()),exactEndpointSectionErrorsM={'branch':start_errors,'priorPlatform':enderrs},
 mappedLandAudit=audit,clipLegacyTerrainPolygonXZ=np.r_[A,B[::-1]].tolist(),mesh=stats,
 caveats=['The lower endpoint 4.2m value was reported as the lowest point somewhere in Fudu World section, not at station18. Actual slope and grade profile therefore unverified. The 5.37m source value is a design approach datum, not current survey.', 'No new bank, railing, buildings or access authorization inferred. A narrow land strip avoids existing building and pier polygons. Prior broader bank-supported platform remains unchanged. Candidate should be rendered/validated before selection.','Current terrain must be locally clipped if testing this candidate; no scene modified.'])
(OUT/'lower-18m-datum-transition-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps({k:v for k,v in rep.items()if k!='clipLegacyTerrainPolygonXZ'},indent=2))
