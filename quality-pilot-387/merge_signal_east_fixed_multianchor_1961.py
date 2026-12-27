"""Merge three static reconstructed skyline surface sets. Secondary cells are
retained only for genuine missing rays or supported disocclusions; matched
surfaces are not duplicated. Also create fixed-world depth/sky masks for
optional fallback occlusion. Never use held-out imagery.
"""
import numpy as np,cv2,json
from dense_signal_east_planesweep_1958 import O,C,F,W,H,cx,cy,A,load
anchors=[53,59,77]
def project(p,i):
 v=(p-C[i])@A.T;z=v[:,2];xy=v[:,:2]/np.maximum(z[:,None],.001)*F+[cx-.5,cy-.5];x,y=np.rint(xy).astype(int).T
 inside=(x>=1)&(x<W-1)&(y>=1)&(y<H-1)&(z>300)&(z<2200)
 return np.clip(x,0,W-1),np.clip(y,0,H-1),z,inside
def depthmap(p,i):
 x,y,z,k=project(p,i);x=x[k];y=y[k];z=z[k]
 data=np.full(H*W,np.inf,np.float32)
 for dx,dy in [(0,0),(-1,0),(1,0),(0,-1),(0,1)]:
  np.minimum.at(data,(y+dy)*W+x+dx,z)
 data=data.reshape(H,W);data[~np.isfinite(data)]=0
 return data
def known_sky(i):
 t=np.load(O/f'dense-ref{i}-private.npz')['skyline'];sky=np.zeros((H,W),np.uint8);sky[:t.shape[0]]=(~t).astype(np.uint8);sky[int(cy-8):]=0
 sky=cv2.erode(sky,np.ones((7,7),np.uint8))
 return sky.astype(bool)
sky={i:known_sky(i) for i in anchors};selected={};accepted_points=[];prev={};reports=[]
for i in anchors:
 d=np.load(O/f'east-native-fixed-cells{i}-private.npz');verts=d['position'].reshape(-1,4,3);uv=d['uv'].reshape(-1,4,2);p=verts.mean(1);obs=d['observed'];sup=d['supported'];chosen=np.ones(len(p),bool)
 dup=np.zeros(len(p),bool);skyConflict=np.zeros(len(p),bool);foregroundConflict=np.zeros(len(p),bool);disoccluded=np.zeros(len(p),bool)
 # exclude inferred secondary cells that project into definitely visible empty sky in another training view
 for j in anchors:
  if j==i:continue
  x,y,z,k=project(p,j);skyConflict|=k&sky[j][y,x]
 for j,zmap in prev.items():
  x,y,z,k=project(p,j);q=zmap[y,x];has=k&(q>0)
  tol=np.maximum(24,q*.04)
  dup|=has&(np.abs(z-q)<tol)
  foregroundConflict|=has&(z<q-tol)
  disoccluded|=has&(z>q+tol)
 if prev:
  chosen&=~dup
  chosen&=~skyConflict
  # physical foreground conflicts are rejected; farther disocclusions need observed (not completed) depth
  chosen&=~foregroundConflict
  chosen&=(~disoccluded)|obs
 else:
  # source53 is the clean primary texture; only discard sky contradictions if not genuinely observed
  chosen&=(~skyConflict)|sup
 v=verts[chosen].reshape(-1,3);u=uv[chosen].reshape(-1,2);q=np.arange(len(v),dtype=np.int32).reshape(-1,4)
 np.savez_compressed(O/f'east-native-merged-cells{i}-private.npz',position=v,uv=u,quads=q,observed=obs[chosen],supported=sup[chosen])
 accepted_points.append(p[chosen]);prev[i]=depthmap(p[chosen],i)
 # Update earlier maps with all accepted cells in the fixed frame for later duplicate rejection.
 for j in prev:prev[j]=depthmap(np.concatenate(accepted_points),j)
 reports.append({'anchorTrainingRow':i,'candidateCells':len(p),'retainedCells':int(chosen.sum()),'retainedObserved':int((chosen&obs).sum()),'retainedSupported':int((chosen&sup).sum()),'duplicateCandidates':int(dup.sum()),'skyConflictCandidates':int(skyConflict.sum()),'foregroundConflictCandidates':int(foregroundConflict.sum()),'observedDisocclusionsRetained':int((chosen&disoccluded&obs).sum())})
# Fixed visibility masks for original incorrect fallback geometry. B=depth/2200; R=actual
# reconstructed coverage; G=confident source sky. No view-dependent lookups at runtime.
P=np.concatenate(accepted_points)
for i in anchors:
 z=depthmap(P,i);rgba=np.zeros((H,W,3),np.uint16);rgba[:,:,2]=(z>0)*65535;rgba[:,:,1]=sky[i]*65535;rgba[:,:,0]=np.uint16(np.clip(z/2200,0,1)*65535)
 cv2.imwrite(str(O/f'east-merged-fallback-mask{i}-private.png'),rgba)
rep={'anchors':reports,'retainedCells':len(P),'limits':'Three training-only fixed cell sets; duplicates/foreground conflicts/known-sky contradictions excluded, farther disocclusions require observed stereo. Mask depth is 16-bit forward distance/2200; no selection against reserved photos yet.'}
(O/'east-native-merged-cells-public.json').write_text(json.dumps(rep,indent=2));print(rep)
