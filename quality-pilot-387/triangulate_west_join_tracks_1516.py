"""Reconstruct actual static feature-track candidates across old/new
Bund join. Training pair edges only; reserve photo colors not accessed.
Multi-view fit, geometric gates and separate held-feature observations."""
import numpy as np,json
from pathlib import Path
from scipy.spatial.transform import Rotation
p=Path('quality-pilot-387/journey-expansion-1493');src=p/'west-join-feature-refine-1513';d=p/'west-join-tracks-1516';d.mkdir(exist_ok=True)
z=np.load(src/'join-observations-1513-private.npz');cam=json.load(open(src/'camera-list-1513-private.json'))
I,J,A,B,T=[z[k]for k in ['I','J','A','B','train']]
C=z['baselineC'].copy();R=z['baselineR'].copy();P=z['correctedParams'];n0=len(cam)-len(P);C[n0:,1]+=P[:,3];R[n0:]=Rotation.from_rotvec(P[:,:3]).as_matrix()@R[n0:]
# Union only identical keypoint rays observed in same camera; reserve
# correspondence edges never used to build tracks.
lookup={};parent=[];nodes=[]
def idx(i,r):
 k=(int(i),*np.round(r,8))
 if k not in lookup:lookup[k]=len(nodes);nodes.append((i,r));parent.append(len(parent))
 return lookup[k]
def root(i):
 while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
 return i
for i,j,a,b,t in zip(I,J,A,B,T):
 if t:
  x=root(idx(i,a));y=root(idx(j,b));parent[x]=y
groups={}
for i in range(len(nodes)):groups.setdefault(root(i),[]).append(i)
records=[];points=[];candidates=0;degenerate=0
for ids in groups.values():
 cams=np.array([nodes[k][0]for k in ids]);rays=np.array([nodes[k][1]for k in ids])
 if len(cams)<3 or len(set(cams))!=len(cams) or not np.any(cams>=n0):continue
 candidates+=1;D=np.einsum('nij,nj->ni',R[cams],rays);O=C[cams];L=np.eye(3)[None]-D[:,:,None]*D[:,None,:]
 try:
  M=L.sum(0);X=np.linalg.solve(M,np.einsum('nij,nj->i',L,O))
 except np.linalg.LinAlgError:degenerate+=1;continue
 v=X-O;depth=np.sum(v*D,axis=1);metric=np.linalg.norm(np.cross(v,D),axis=1);err=np.arctan2(metric,depth)*180/np.pi
 baseline=np.max(np.linalg.norm(O[:,None]-O[None,:],axis=-1));ang=np.max(np.arccos(np.clip(D@D.T,-1,1)))*180/np.pi
 if not (np.all(depth>4) and np.max(depth)<450 and baseline>=5 and ang>=.35 and np.median(err)<.12 and np.max(err)<.30):continue
 records.append({'cameras':cams.tolist(),'angleMedianDeg':float(np.median(err)),'angleMaxDeg':float(max(err)),'baselineM':float(baseline),'depthMedianM':float(np.median(depth)),'crossJoin':bool(np.any(cams<n0)and np.any(cams>=n0))});points.append(X)
points=np.array(points);cross=np.array([q['crossJoin']for q in records],bool)
rep={'trainEdges':int(T.sum()),'reservedEdgesExcluded':int((~T).sum()),'uniqueFeatureNodes':len(nodes),'trackComponents':len(groups),'eligibleThreeViewTracks':candidates,'acceptedThreeViewTracks':len(records),'crossJoinTracks':int(cross.sum()),'near20mTracks':sum(q['depthMedianM']<20 for q in records),'medianReprojectionDeg':float(np.median([q['angleMedianDeg']for q in records])),'medianBaselineM':float(np.median([q['baselineM']for q in records])),'limits':'Three-view triangulated candidate landmarks; moving/static classification not independently verified, track geometry not dense reconstruction. Only training edges used. Whole photo holdouts still untouched.'}
np.savez_compressed(d/'join-tracks-1516-private.npz',xyz=points,cross=cross,C=C,R=R)
(d/'join-tracks-1516-public.json').write_text(json.dumps(rep,indent=2))
(d/'join-tracks-details-private.json').write_text(json.dumps(records))
print(rep,flush=True)
