"""Triangulate upper clock-housing visible vertical plane corners from true
calibrated training panoramas. Manual points include cornice under-edge and
clock panel sill above outer trim; no held-out colors. Treat fits as candidate
geometry only, and reject uncertain rays rather than cosmetic warp."""
import numpy as np,json
from pathlib import Path
p=Path('quality-pilot-387/customs-north-clock-598');D={q['key']:q for q in json.load(open(p/'manifest.json'))['sources']}
# x,y in actual 1200px perspective crops. Near east/north shared corner,
# upper and lower straight face intersection, independent of clock centroids.
tracks={
'NE-upper':{-20:(607,567),0:(609,566),30:(615,564.5),55:(627,558)},
'NE-lower':{-20:(607,607.5),0:(608.5,607.5),30:(615,609),55:(627,609.5)},
'ESE-upper':{-20:(585,576),0:(583,576),30:(575,573.5),55:(571,573)},
'NWN-upper':{-20:(637,571),0:(643,570.5),30:(648,573),55:(649,577)}
}
def triangulate(obs):
 C=[];V=[];Q=[];U=[]
 for z,uv in obs.items():
  q=D[f'view-{z}'];R=np.array(q['rotationWorldToCamera']);w,h=q['imageSize'];fx,fy,cx,cy=np.array(q['intrinsicsNormalized'])*[w,h,w,h];v=np.array([(uv[0]+.5-cx)/fx,(uv[1]+.5-cy)/fy,1])@R;v/=np.linalg.norm(v);C.append(q['cameraWorldM']);V.append(v);Q.append((R,fx,fy,cx,cy));U.append(uv)
 C=np.array(C);V=np.array(V);U=np.array(U)
 def fit(ids):
  mm=np.eye(3)-V[ids,:,None]*V[ids,None,:];return np.linalg.solve(mm.sum(0),(mm@C[ids,:,None]).sum(0).ravel())
 X=fit(np.arange(len(C)));L=[fit(np.array([j for j in range(len(C)) if i!=j])) for i in range(len(C))]
 def err(x,i):
  R,fx,fy,cx,cy=Q[i];v=R@(x-C[i]);return float(np.linalg.norm(v[:2]/v[2]*[fx,fy]+[cx,cy]-.5-U[i]))
 e=[err(X,j) for j in range(len(C))];loo=[err(x,j) for j,x in enumerate(L)]
 return dict(worldM=X.tolist(),observations=obs,fitPx=e,looPx=loo,medianFitPx=float(np.median(e)),medianLOOPx=float(np.median(loo)),maxLOOWorldM=float(max(np.linalg.norm(x-X) for x in L)))
r={k:triangulate(v) for k,v in tracks.items()};(p/'housing-fit-601-private.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
