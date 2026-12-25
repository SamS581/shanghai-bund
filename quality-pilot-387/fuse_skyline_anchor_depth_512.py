"""Cross-check the three independently swept training anchor surfaces in
metric world coordinates. Only accepted depth samples enter the cross-anchor
consensus; no withheld photo, no nearest fill. Candidate geometry data stays
private. This is preparation for multi-anchor surface/texture fusion."""
import json,numpy as np,math
from pathlib import Path
from scipy.spatial import cKDTree
from PIL import Image
p=Path('quality-pilot-387');src=p/'skyline-sweep-502';out=p/'skyline-anchor-fusion-512';out.mkdir(exist_ok=True)
views={q['id']:q for q in json.load(open(src/'views-private.json'))};paths=[p/'skyline-sweep-south-511',p/'skyline-sweep-503',p/'skyline-sweep-north-511'];cloud=[];rgb=[];srcIndex=[];names=[]
for k,d in enumerate(paths):
 rep=json.load(open(d/'report.json'));q=views[rep['trainingAnchorId']];D=np.load(d/'depth-private.npz');X=D['depthX'];m=D['valid']&np.isfinite(X)
 y,x=np.where(m);C=np.array(q['C']);dx=X[m]-C[0];P=np.stack([X[m],C[1]+(q['cy']-y-.5)/q['f']*dx,C[2]+(x+.5-q['shape'][1]/2)/q['f']*dx],-1).astype('f4');A=np.asarray(Image.open(src/(q['id']+'.jpg')).convert('RGB'))
 cloud.append(P);rgb.append(A[y,x]);srcIndex.append(np.full(len(P),k,'u1'));names.append(q['id'])
trees=[cKDTree(P) for P in cloud];outP=[];outC=[];outS=[];rows=[]
for k,P in enumerate(cloud):
 distances=[];points=[];colors=[]
 for j in range(len(cloud)):
  if j==k:continue
  dist,idx=trees[j].query(P,k=1,workers=2);distances.append(dist);points.append(cloud[j][idx]);colors.append(rgb[j][idx])
 ds=np.array(distances);ps=np.stack(points);valid=ds<14.;count=1+valid.sum(0);good=count>=2
 # Smooth actual supported sample position with robust inverse-distance
 # weighting. Do not average source RGB across dusk exposure changes.
 ww=np.where(valid,1/(3+ds),0);fused=(P/3.+(ps*ww[...,None]).sum(0))/(1/3.+ww.sum(0)[:,None])
 outP.append(fused[good].astype('f4'));outC.append(rgb[k][good]);outS.append(count[good].astype('u1'))
 rows.append({'trainingAnchorId':names[k],'acceptedSweepDepthSamples':len(P),'crossAnchorSupportedSamples':int(good.sum()),'threeAnchorSupportedSamples':int((count==3).sum()),'medianNearestAnchorDistanceM':float(np.median(np.min(ds,axis=0))),'supportThresholdM':14.})
P=np.concatenate(outP);C=np.concatenate(outC);S=np.concatenate(outS)
# Voxel deduplicate for a shared metric training field (unaltered real color
# from chosen source with maximum support in each voxel).
vox=np.floor(P/2.5).astype('i4');order=np.argsort(S,kind='stable')[::-1];_,ind=np.unique(vox[order],axis=0,return_index=True);k=order[ind]
np.savez_compressed(out/'fused-world-samples-private.npz',points=P[k],rgb=C[k],support=S[k])
rep={'trainingAnchors':rows,'combinedAcceptedBeforeCrossCheck':int(sum(len(q) for q in cloud)),'crossSupportedBeforeVoxel':int(len(P)),'fusedUniqueMetricVoxels':int(len(k)),'threeAnchorUniqueVoxels':int((S[k]==3).sum()),'voxelM':2.5,'limits':'Cross-anchor support threshold 14m; not calibrated as exact building geometry. Only source-accepted depth samples included. Future fixed surface reconstruction requires actual heldout comparisons.'}
(out/'report.json').write_text(json.dumps(rep,indent=2));print(rep)
