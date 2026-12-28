"""Source-only calibrated multi-view SIFT tracks for the striped Signal
Tower annex. Use three training panorama cuts, geometric reprojection
consistency and robust plane fitting; no reserves or current mesh fitting."""
import numpy as np,cv2,json,itertools
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];M=json.loads((R/'northern-striped-annex-landmark-marks-private.json').read_text());rows=[49,50,51]
# Native manual ROI excludes curved tower, most branches and foreground.
regions={int(i):v for i,v in json.loads((R/'northern-striped-annex-plane-rois-private.json').read_text()).items()}
sift=cv2.SIFT_create(nfeatures=5000,contrastThreshold=.012,edgeThreshold=12);kp={};desc={}
for i in rows:
 a=cv2.imread(str(R/f'northern-lawn-landward-training{i}-private.jpg'));grey=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);m=np.zeros(grey.shape,np.uint8);cv2.fillPoly(m,[np.array(regions[i],np.int32)],255);k,d=sift.detectAndCompute(grey,m);kp[i]=np.array([x.pt for x in k]);desc[i]=d;print(i,len(k))
def ray(i,uv):
 d=np.r_[(uv-K[:2,2])/K[0,0],1]@A;return d/np.linalg.norm(d)
def tri(obs):
 H=np.zeros((3,3));v=np.zeros(3)
 for i,j in obs:
  d=ray(i,kp[i][j]);B=np.eye(3)-np.outer(d,d);H+=B;v+=B@C[i]
 try:p=np.linalg.solve(H,v)
 except np.linalg.LinAlgError:return None,None
 er=[]
 for i,j in obs:
  d=(p-C[i])@A.T
  if d[2]<2:return None,None
  x=d[:2]/d[2]*K[0,0]+K[:2,2];er.append(float(np.linalg.norm(x-kp[i][j])))
 return p,er
bf=cv2.BFMatcher();pairs={}
for i,j in itertools.combinations(rows,2):
 raw=bf.knnMatch(desc[i],desc[j],k=2);rev=bf.knnMatch(desc[j],desc[i],k=2);rr={a.queryIdx:a.trainIdx for a,b in rev if a.distance<.78*b.distance};keep={}
 for a,b in raw:
  if a.distance>=.78*b.distance or rr.get(a.trainIdx)!=a.queryIdx:continue
  p,e=tri([(i,a.queryIdx),(j,a.trainIdx)])
  if p is None or max(e)>2.8 or not(-7<p[1]<7):continue
  keep[a.queryIdx]=a.trainIdx
 pairs[i,j]=keep;print('pair',i,j,len(keep))
tracks=[]
for k,j in pairs[49,50].items():
 l=pairs[49,51].get(k)
 if l is None:continue
 l2=pairs[50,51].get(j)
 if l2 is not None and np.linalg.norm(kp[51][l2]-kp[51][l])>3:continue
 p,e=tri([(49,k),(50,j),(51,l)])
 if p is None or max(e)>3:continue
 tracks.append({'point':p.tolist(),'errorPx':e,'observations':[(49,kp[49][k].tolist()),(50,kp[50][j].tolist()),(51,kp[51][l].tolist())]})
print('three-view tracks',len(tracks))
three=len(tracks)
# If sparse three-view matches, use corroborated independent pair groups
# for a diagnostic plane, not a claimed dense or exact 3-view reconstruction.
pairsOnly=[]
for (i,j),match in pairs.items():
 for k,l in match.items():
  p,e=tri([(i,k),(j,l)])
  if p is None or max(e)>2.8:continue
  pairsOnly.append({'point':p.tolist(),'errorPx':e,'observations':[(i,kp[i][k].tolist()),(j,kp[j][l].tolist())],'pair':[i,j]})
tracks=tracks+pairsOnly
assert len(tracks)>=20
P=np.array([q['point']for q in tracks]);xz=P[:,[0,2]];rng=np.random.default_rng(2003);best=None
# Vertical plane; RANSAC line in horizontal coordinates.
for _ in range(1500):
 i,j=rng.choice(len(xz),2,replace=False);d=xz[j]-xz[i]
 if np.linalg.norm(d)<1:continue
 n=np.array([-d[1],d[0]])/np.linalg.norm(d);e=np.abs((xz-xz[i])@n);inl=e<.25
 score=(inl.sum(),-float(np.median(e[inl]))if inl.any()else -1)
 if best is None or score>best[0]:best=(score,inl)
assert best and best[0][0]>=6
I=best[1];center=xz[I].mean(0);_,_,v=np.linalg.svd(xz[I]-center);normal=v[-1];along=v[0];dist=(xz-center)@normal
# Orient normal toward source cameras.
if (C[50,[0,2]]-center)@normal<0:normal=-normal;dist=-dist
I=np.abs(dist)<.27
np.savez_compressed(R/'northern-striped-annex-plane-tracks-private.npz',points=P,inliers=I,centerXZ=center,normal=normal,along=along)
(R/'northern-striped-annex-plane-tracks-private.json').write_text(json.dumps(tracks,indent=2));pub={'limits':'Three training calibrated cuts, mutual descriptor matches and positive-depth reprojection, robust vertical-plane consensus. Repeated stripes/occlusion and source pose accuracy limit survey confidence. No reserved view or model fitting.','pairMatches':{f'{i}-{j}':len(x)for (i,j),x in pairs.items()},'threeViewTracks':three,'independentPairRecords':len(pairsOnly),'pairGroupsInPlane':sorted(set(str(r.get('pair','three'))for r,yes in zip(tracks,I)if yes)),'planeInliers':int(I.sum()),'planeMedianAbsResidualM':float(np.median(np.abs(dist[I]))),'planeInlierHeightExtentM':float(np.ptp(P[I,1])),'planeInlierWidthM':float(np.ptp((xz[I]-center)@along)),'medianReprojectionPx':float(np.median([q for r in tracks for q in r['errorPx']]))}
(R/'northern-striped-annex-plane-tracks-public.json').write_text(json.dumps(pub,indent=2));print(pub)
