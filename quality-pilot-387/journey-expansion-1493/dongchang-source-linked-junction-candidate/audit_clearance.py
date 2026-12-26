"""Exact nominal quad collision and sampled guard clearance; not as-built proof."""
import numpy as np,json
from pathlib import Path
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent;a=np.load(D/'source-linked-route-centerline.npz');s=a['station'];p=a['xz'];st=a['main_station'];m=a['main_xz'];h=a['main_Y'];l=a['main_left'];r=a['main_right'];w=r-l
def norm(P):
 t=np.gradient(P,axis=0);t/=np.linalg.norm(t,axis=1)[:,None];return np.column_stack([-t[:,1],t[:,0]])
n=norm(m);q=norm(p);B0=p-q*1.35;B1=p+q*1.35
# Reconstruct actual branch normals from guard/deck exported side rings instead of gradient
# to avoid unequal station-spacing derivatives. Saved source centerline doesn't
# include generated tangent yet, so use actual mesh left/right cross sections
# from first step segment ring vertices. Each piece repeats shared endpoints.
z=np.load(D/'north-stepped-48m-source-width-unselected.npz');v=z['vertices'];# four verts each ring
# Per-step ring vertices: use unique exact xz cross section, sorted by nearest centerline.
V=v.reshape(-1,4,3);A=V[:,0,[0,2]];C=V[:,1,[0,2]];ctr=(A+C)/2
tree=cKDTree(ctr);idx=tree.query(p[s<=a['branch_sections'][1]+1e-7])[1]
B0[:len(idx)]=A[idx];B1[:len(idx)]=C[idx]
def quads(A,B):return np.stack([A[:-1],B[:-1],B[1:],A[1:]],axis=1)
def hit(A,B,eps=.0005):
 for P in (A,B):
  e=np.roll(P,-1,axis=0)-P;axis=np.column_stack([-e[:,1],e[:,0]]);z=np.linalg.norm(axis,axis=1);axis=axis[z>1e-8]/z[z>1e-8,None]
  x=A@axis.T;y=B@axis.T
  if np.any((x.max(0)<=y.min(0)+eps)|(y.max(0)<=x.min(0)+eps)):return False
 return True
M0=m+n*l[:,None];M1=m+n*r[:,None];O0=m-n*w[:,None]/2;O1=m+n*w[:,None]/2
B=quads(B0,B1);Q=quads(M0,M1);O=quads(O0,O1)
mid=(p[:-1]+p[1:])/2;mm=(m[:-1]+m[1:])/2;near=cKDTree(mm).query_ball_point(mid,10)
limit=int(np.sum(s[:-1]<a['branch_sections'][1]))
original=[];new=[]
for i,idxs in enumerate(near[:limit]):
 for j in idxs:
  if hit(B[i],O[j]):original.append([i,j])
  if hit(B[i],Q[j]):new.append([i,j])
# Same criterion before/after, more meaningful than comparing approximate count.
pairs=[];near2=cKDTree(mm).query_ball_point(mm,20)
for i,idxs in enumerate(near2):
 for j in idxs:
  if j<=i or abs(st[j]-st[i])<15.:continue
  if hit(Q[i],Q[j]):
   # Conservative vertical gap using worst cross-section approach elevation
   # and lower 1.13m guard / upper .68m deck depth.
   y1=h[i:i+2];y2=h[j:j+2]
   d=float(max(y1.min()-y2.max(),y2.min()-y1.max())-.68-1.15)
   pairs.append([i,j,d])
# Direct gate guard sampled vertex distance to source branch centerline within 6m of junction.
def closest_dist(P,Q):
 t=np.diff(Q,axis=0);x=P[:,None,:]-Q[:-1]
 f=np.clip(np.sum(x*t,axis=2)/np.sum(t*t,axis=1),0.,1.);return np.linalg.norm(x-t*f[:,:,None],axis=-1).min(1)
junction=p[s>=s[-1]-8]
selected=[]
for file in ['main-asymmetric-two-openings-unselected.npz','optional-roof-guard-links-unselected.npz']:
 z=np.load(D/file);v=z['vertices'].astype(float);f=z['triangles'];mat=z['material_ids']
 # Material3/4 are guard fins/caps, matching source material style. Exclude
 # under-deck supports material2. Fin/ring top clearance only.
 ids=np.unique(f[np.isin(mat,[3,4])].ravel());v=v[ids]
 ok=(v[:,1]>1.63+.02)&(v[:,1]<2.85)&(np.linalg.norm(v[:,[0,2]]-junction.mean(0),axis=1)<14)
 v=v[ok];d=closest_dist(v[:,[0,2]],junction);selected.append(dict(file=file,vertices=len(v),minimumDistanceToNominalJunctionCenterlineM=float(d.min())))
out=dict(status='nominal mesh diagnostics only, not as-built clearances',sameSamplingOriginalSymmetricBranchOverlapPairs=len(original),sameSamplingAsymmetricBranchOverlapPairs=len(new),nonlocalMainPlanOverlapPairs=len(pairs),minimumGuardToOverpassSoffitGapM=float(min(x[2]for x in pairs))if pairs else None,gateGuardNearestCenterline=selected,caveats=['Convex quad test excludes joints within 15m; exact exported branch rings used. Main profile remains prior nominal design datum hypothesis. Source slight elevation/offset uncertainty far exceeds narrow edge separation.', 'Gate guard vertex distances are not guaranteed body-swept collision tests.'])
(D/'source-linked-clearance-audit-public.json').write_text(json.dumps(out,indent=2));print(out)
