"""A synthetic visitor arrangement from coarse anonymous observed density per longitudinal bin.
No individuals are recreated or tracked. Keep corridor clear, test ray support again in Blender.
"""
from pathlib import Path
import numpy as np,json
from scipy.spatial import cKDTree
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-local-crowd-audit-1836';O.mkdir(exist_ok=True);V=np.load(J/'signal-deck-native-ground-1808/selected-deck-grid-private.npz')['V'];cams=json.load(open(J/'signal-tree-instance-training-1826/crown-training-cameras-public.json'))['views']
# Actual captured centerline positions, only horizontal clearance significance.
track=np.asarray([q['C'] for q in cams])[:,[0,2]]
area=0.
for i in range(V.shape[0]-1):
 p=V[i];q=V[i+1];area+=float((np.linalg.norm(np.cross(q[:-1]-p[:-1],q[1:]-p[:-1]),axis=1)/2+np.linalg.norm(np.cross(q[1:]-p[:-1],p[1:]-p[:-1]),axis=1)/2).sum())
# interpolated grid, safe side clearance (about 1.1m edges) and 1.7m observed camera centerline.
rng=np.random.default_rng(21564);P=[];props=[];targets=[(555,565,2),(565,575,3),(575,585,6),(585,595,7),(595,605,6)]
def point(i,t):
 j=int(np.floor(t*24));a=t*24-j;return V[i,j]*(1-a)+V[i,j+1]*a
for lo,hi,n in targets:
 accepted=0
 for _ in range(3000):
  if accepted>=n:break
  i=int(rng.integers(3,120));width=np.linalg.norm(V[i,-1,[0,2]]-V[i,0,[0,2]])
  margin=max(.055,1.1/width)
  # Prefer western and eastern exterior bands, leave center walk available.
  t=float(rng.choice([rng.uniform(margin,.34),rng.uniform(.60,1-margin)]))
  q=point(i,t)
  if not lo<=q[2]<hi:continue
  if np.min(np.linalg.norm(track-q[[0,2]],axis=1))<2.:continue
  a=np.asarray(P)
  if len(P) and np.min(np.linalg.norm(a[:,[0,2]]-q[[0,2]],axis=1))<.95:continue
  # A mix of simple scene-facing and promenade-facing poses. These are inferred, not observed individuals.
  tangent=V[min(122,i+1),12,[0,2]]-V[max(0,i-1),12,[0,2]]
  heading=np.arctan2(tangent[1],tangent[0])+rng.choice([0,np.pi,np.pi/2,-np.pi/2])+rng.normal(0,.16)
  P.append(q);props.append({'worldXYZ':q.tolist(),'headingRad':float(heading),'scale':float(rng.uniform(.91,1.07)),'phase':float(rng.random()),'acrossFraction':t,'worldClearanceFromCapturedPositionsM':float(np.min(np.linalg.norm(track-q[[0,2]],axis=1)))})
  accepted+=1
(O/'visitor-layout-private.json').write_text(json.dumps(props,indent=2))
summary={'limits':'Illustrative anonymous static visitor layout, not reconstructed personal appearances or positions. Source density is lower-bound visible snapshot and not temporally synchronized. No actual visitor models inserted yet. Physical surface and navigation collision must be validated by scene raycasts and path test.','observedGridSurfaceAreaM2':area,'proposedAnonymousVisitors':len(P),'overallDensityPer100M2':len(P)/area*100,'nominalBinTargets':targets,'closestPersonToCapturedPositionsM':min(x['worldClearanceFromCapturedPositionsM'] for x in props)}
(O/'visitor-layout-public.json').write_text(json.dumps(summary,indent=2));print(summary)
