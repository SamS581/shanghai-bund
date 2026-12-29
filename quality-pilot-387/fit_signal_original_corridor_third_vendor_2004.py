"""Anonymous mobile vendor scenery fit from marked training images only.
Umbrella apex is triangulated; canopy span, folded fabric and cart body are
inferred from apparent extents, not a fixed-date stationary object survey."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
C={q['row']:q for q in json.load(open(R/'original-corridor-third-north-training-cameras-private.json'))}
M=json.load(open(R/'original-corridor-third-vendor-training-marks-private.json'))
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
r=[];orig=[]
for k,v in M.items():
 q=C[int(k)];assert q['part']=='train';p=np.array(q['cameraLocalM']);d=np.r_[(np.array(v['apex'])-q['principal'])/q['focalPx'],1.]@np.array(q['cameraFrame']);d/=np.linalg.norm(d);r.append(d);orig.append(p)
def fit(inds):
 rr=np.array(r)[inds];p=np.array(orig)[inds];A=np.eye(3)[None]-rr[:,:,None]*rr[:,None,:];return np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,p))
def project(x,q):
 p=(x-np.asarray(q['cameraLocalM']))@np.asarray(q['cameraFrame']).T;return np.asarray(q['principal'])+p[:2]*q['focalPx']/p[2]
x=fit(np.arange(len(r)));err=[];loo=[];width=[]
for j,(k,v) in enumerate(M.items()):
 q=C[int(k)];err.append(float(np.linalg.norm(project(x,q)-v['apex'])));loo.append(float(np.linalg.norm(project(fit([i for i in range(len(r)) if i!=j]),q)-v['apex'])));depth=((x-np.array(q['cameraLocalM']))@np.array(q['cameraFrame']).T)[2];width.append(v['spanPx']*depth/q['focalPx'])
V=np.array(json.load(open(R/'original-corridor-third-refined-deck-private.json'))['vertices']).reshape(-1,31,3);w=B@x
dist,ix=cKDTree(V.reshape(-1,3)[:,:2]).query(w[:2]);i,j=np.unravel_index(ix,V.shape[:2]);floor=V[i,j,2]
out=dict(apexWorld=w.tolist(),trainingRows=len(r),medianReprojectionPx=float(np.median(err)),leaveOneTrainingViewMedianPx=float(np.median(loo)),perViewErrors=err,perViewLeaveOne=loo,apparentCanopyWidthM=float(np.median(width)),nearestDeckRow=int(i),nearestDeckAcrossIndex=int(j),nearestDeckOffsetM=float(dist),apexAboveNearbyDeckM=float(w[2]-floor),limits='Transient anonymous scenery, not a stationary survey. No people or identifying details retained.')
(R/'original-corridor-third-vendor-fit-private.json').write_text(json.dumps(out,indent=2));print(out)
