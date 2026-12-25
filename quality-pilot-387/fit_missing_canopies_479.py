"""Infer additional canopy envelopes only where measured vegetation remains
outside existing fitted tree volumes. Greedy training-only 0.5m voxel coverage
with independent reserved depth-map validation. Trunk bases explicitly inferred
behind measured planter border; no tree survey claim."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387');a=np.load(p/'canopy-evidence-477.npz');V=a['voxelCenters'];Q=a['reservedPoints'];R=json.load(open(p/'canopy477-tree-centers.json'));fit={r['name']:r for r in json.load(open(p/'canopy477-envelope-fit.json'))['trees'] if r['accepted']};m=json.load(open('release382/Full-scene/scene-manifest.json'));path=np.asarray(m['splat']['routePointsM']);path=path[np.argsort(path[:,2])];zv=path[:,2];xv=path[:,0];bn=m['westBorder']['nodes'];bz=[q['zM'] for q in bn];bo=[q['smoothOffsetM'] for q in bn];bd=[q['smoothDropM'] for q in bn]
def ground(x,z):
 a,b,c=m['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in m['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def west(z):return np.interp(z,zv,xv)+np.interp(z,bz,bo)
C=np.asarray([q['center'] for q in R]);r=np.asarray([fit[q['name']]['candidateRadiusM'] if q['name'] in fit else q['scale'][0]*2.3 for q in R]);h=np.asarray([fit[q['name']]['candidateHeightM'] if q['name'] in fit else q['scale'][2]*4.8 for q in R])
def cover(P,C,r,h):
 d=np.linalg.norm(P[:,None,[0,2]]-C[None,:,[0,2]],axis=-1);dy=P[:,None,1]-C[None,:,1];return ((d<r)&(dy>1)&(dy<h)).any(1)
cov=cover(V,C,r,h);covq=cover(Q,C,r,h);before=float(cov.mean());beforeQ=float(covq.mean());rows=[]
# Candidate fit selected purely by uncovered training voxels, independent
# reserved points validate support and improvement but do not set geometry.
for step in range(22):
 U=V[~cov & (V[:,1]>3.5)];T=Q[~covq & (Q[:,1]>3.5)]
 if len(U)<60 or len(T)<30:break
 hist=np.zeros((250,530),np.float32);x0=-85.;z0=-210.;grid=np.floor((U[:,[0,2]]-[x0,z0])/1.).astype(int);ok=(grid[:,0]>=0)&(grid[:,0]<250)&(grid[:,1]>=0)&(grid[:,1]<530);np.add.at(hist,(grid[ok,0],grid[ok,1]),1);hist=gaussian_filter(hist,2.2)
 # Peaks with minimum actual/added trunk distance; restrict to planted side.
 existing=cKDTree(C[:,[0,2]]);ix,iz=np.mgrid[:250,:530];X=ix+x0+.5;Z=iz+z0+.5;d,_=existing.query(np.stack([X,Z],-1).reshape(-1,2));valid=(X<west(Z)-2.)&(Z>-201)&(Z<293)&(d.reshape(X.shape)>5.5)
 score=np.where(valid,hist,0);picked=None
 for _ in range(50):
  i,j=np.unravel_index(np.argmax(score),score.shape)
  if score[i,j]<.4:break
  x,z=X[i,j],Z[i,j];g=ground(x,z)-np.interp(z,bz,bd)-.1;radius=5.5;local=np.linalg.norm(U[:,[0,2]]-[x,z],axis=1);sel=local<radius
  if sel.sum()<60:score[max(0,i-3):i+4,max(0,j-3):j+4]=0;continue
  H=float(np.clip(np.percentile(U[sel,1]-g,95),5,19));radius=float(np.clip(np.percentile(local[sel],90),3,6.5));cv=cover(V,np.array([[x,g,z]]),np.array([radius]),np.array([H]));cvq=cover(Q,np.array([[x,g,z]]),np.array([radius]),np.array([H]));n=int((cv&~cov).sum());nq=int((cvq&~covq).sum())
  if n<65 or nq<35:score[max(0,i-3):i+4,max(0,j-3):j+4]=0;continue
  qr=Q[cvq&~covq];Ht=float(np.percentile(qr[:,1]-g,95));qrad=float(np.percentile(np.linalg.norm(qr[:,[0,2]]-[x,z],axis=1),90))
  # We compare untruncated independent points around the potential canopy to
  # prevent accepting only by clipping the heldout to the candidate height.
  qnear=T[np.linalg.norm(T[:,[0,2]]-[x,z],axis=1)<5.5]
  if len(qnear)<35:score[max(0,i-3):i+4,max(0,j-3):j+4]=0;continue
  Ht=float(np.percentile(qnear[:,1]-g,95))
  if abs(H-Ht)>2.2:score[max(0,i-3):i+4,max(0,j-3):j+4]=0;continue
  picked=(x,g,z,radius,H,n,nq,Ht,cv,cvq);break
 if picked is None:break
 x,g,z,radius,H,n,nq,Ht,cv,cvq=picked;C=np.vstack([C,[x,g,z]]);r=np.r_[r,radius];h=np.r_[h,H];cov|=cv;covq|=cvq;rows.append({'centerM':[float(x),float(g),float(z)],'radiusM':radius,'heightM':H,'trainingNewVoxels':n,'reservedNewPointSamples':nq,'reservedTop95M':Ht,'distanceBehindBorderM':float(west(z)-x),'limits':'Trunk center inferred behind measured border, canopy envelope fits visible stereo.'})
rep={'candidateNewTrees':len(rows),'trainVoxelCoverageBefore':before,'trainVoxelCoverageAfter':float(cov.mean()),'reservedPointCoverageBefore':beforeQ,'reservedPointCoverageAfter':float(covq.mean()),'newTrees':rows,'limits':'Bounding cylinder coverage, not actual branch geometry. Greedy candidate gated by independent reserved map support; actual novel-view test required.'};(p/'missing-canopies-479-fit.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='newTrees'},flush=True)
