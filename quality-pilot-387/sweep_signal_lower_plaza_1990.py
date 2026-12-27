"""Training-only plane sweep for flat plaza, using calibrated source color.
The score is diagnostic photometric agreement, not independent geometry proof."""
import numpy as np,cv2,json,itertools
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];G=np.load(O/'lower-plaza-training-ground-ray-private.npz')['points']
# Restrict to shape supported by actual model material rays; reject isolated
# far-city land points before atlas allocation. 0.20m coarse plane sweep.
lo=np.percentile(G[:,[0,2]],5,axis=0);hi=np.percentile(G[:,[0,2]],95,axis=0);x,z=np.meshgrid(np.arange(lo[0],hi[0],.20),np.arange(lo[1],hi[1],.20));N=x.size
P=np.c_[x.ravel(),np.zeros(N),z.ravel()];rows=[62,63,65,67,68]
ims={i:cv2.imread(str(O/f'lower-plaza-training{i}-native-private.jpg')).astype(np.float32)/255 for i in rows}
masks={i:cv2.imread(str(O/f'lower-plaza-training{i}-mask-private.png'),0)for i in rows}
# Precomputed gradients help separate correct paving feature alignment from
# a flat ambiguous color. Pair comparison requires 0.9m camera baseline.
grads={}
for i,im in ims.items():
 g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);grads[i]=np.stack([cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)/8,cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)/8],axis=-1)
def proj(y):
 P[:,1]=y;colors=[];valid=[];grad=[]
 for i in rows:
  q=(P-C[i])@A.T;uv=q@K.T;uv=uv[:,:2]/uv[:,2:3];u=uv[:,0].astype(np.float32).reshape(x.shape);v=uv[:,1].astype(np.float32).reshape(x.shape)
  ok=(q[:,2]>0)&(cv2.remap(masks[i],u,v,cv2.INTER_NEAREST).ravel()>0)
  c=cv2.remap(ims[i],u,v,cv2.INTER_LINEAR).reshape(-1,3);g=cv2.remap(grads[i],u,v,cv2.INTER_LINEAR).reshape(-1,2)
  # Reject strongly colored pixels / very dark moving person or objects;
  # modest stone contrast and dark joints still remain.
  ok &= (c.max(1)-c.min(1)<.24)&(c.mean(1)>.16)
  colors.append(c);valid.append(ok);grad.append(g)
 colors=np.array(colors);valid=np.array(valid);grad=np.array(grad)
 errors=[];support=[]
 for a,b in itertools.combinations(range(len(rows)),2):
  if np.linalg.norm(C[rows[a]]-C[rows[b]])<.9:continue
  ok=valid[a]&valid[b];er=np.abs(colors[a]-colors[b]).mean(1)+.7*np.abs(grad[a]-grad[b]).mean(1)
  errors.append(er);support.append(ok)
 return np.array(errors),np.array(support),colors,valid
# Choose on common support across all plausible near-ground heights, not
# varying overlap which otherwise rewards a candidate with fewer texels.
heights=np.arange(-7.0,-5.1+.001,.10);passes=[]
for h in heights:
 er,ok,_,_=proj(h);passes.append((er,ok))
common=np.logical_and.reduce([o for e,o in passes])
if common.sum()<100:
 # Pair-wise fixed conservative support from central plausible subset.
 central=np.abs(heights-np.median(G[:,1]))<.65
 common=np.logical_and.reduce([o for (e,o),on in zip(passes,central) if on])
score=[]
for h,(e,o) in zip(heights,passes):
 mask=common&o
 score.append({'heightCandidate':float(h),'pairSamples':int(mask.sum()),'medianError':float(np.median(e[mask])) if mask.any() else None,'meanClippedError':float(np.clip(e[mask],0,.18).mean()) if mask.any() else None})
# Need substantial support and non-flat minimum to promote depth.
q=[(s['meanClippedError'],i)for i,s in enumerate(score)if s['meanClippedError'] is not None and s['pairSamples']>=100]
assert q,'insufficient common masked coverage'
_,i=min(q);height=float(heights[i]);e,o,c,v=proj(height);count=v.sum(0)
np.savez_compressed(O/'lower-plaza-coarse-sweep-private.npz',gridX=x,gridZ=z,height=height,colors=c,valid=v,rows=rows,commonPairs=common)
# Do not publish actual georeferenced elevations, only relative heights from
# model median and aggregate score trends.
med=float(np.median(G[:,1]));rep={'limits':'Training-only coarse flat-plane appearance sweep, masks and common pair support. No independent geometry proof; feature triangulation insufficient.','testedOffsetsM':[round(s['heightCandidate']-med,3) for s in score],'score':[s['meanClippedError']for s in score],'pairSampleCounts':[s['pairSamples']for s in score],'bestOffsetFromModelMedianM':float(height-med),'commonPairSamples':int(common.sum()),'atLeastTwoViews':int((count>=2).sum()),'atLeastThreeViews':int((count>=3).sum())}
(O/'lower-plaza-sweep-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
