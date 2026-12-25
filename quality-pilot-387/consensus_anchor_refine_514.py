"""Reproject the cross-supported 3-anchor metric cloud back into each
training anchor. Prefer consensus when consistent with that anchor's depth;
leave truly one-view observations and explicitly inferred completion
distinct. No withheld color or geometry inputs."""
import numpy as np,json,cv2
from pathlib import Path
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(1)
p=Path('quality-pilot-387');q=np.load(p/'skyline-anchor-fusion-512/fused-world-samples-private.npz');P=q['points'];support=q['support'];src=p/'skyline-sweep-502';views={q['id']:q for q in json.load(open(src/'views-private.json'))};out=p/'skyline-consensus-514';out.mkdir(exist_ok=True)
folders=[p/'skyline-sweep-south-511',p/'skyline-sweep-503',p/'skyline-sweep-north-511'];rows=[]
for d in folders:
 r=json.load(open(d/'report.json'));v=views[r['trainingAnchorId']];D=np.load(d/'depth-private.npz');orig=D['depthX'];known=D['valid'];photo=D['alpha'];H,W=photo.shape;C=np.array(v['C']);Q=P-C;f=v['f'];cy=v['cy'];X=np.rint(Q[:,2]/Q[:,0]*f+W/2-.5).astype('i4');Y=np.rint(-Q[:,1]/Q[:,0]*f+cy-.5).astype('i4');ok=(Q[:,0]>100)&(X>=0)&(X<W)&(Y>=0)&(Y<H);ix=np.flatnonzero(ok);ix=ix[photo[Y[ix],X[ix]]];old=orig[Y[ix],X[ix]];delta=np.abs(P[ix,0]-old);ix=ix[delta<np.maximum(55,.065*old)]
 # nearest geometrically supported projected point wins; source support at
 # least two anchors already required in fused cloud.
 IX=Y[ix]*W+X[ix];order=np.argsort(P[ix,0]);ix=ix[order];IX=IX[order];_,sel=np.unique(IX,return_index=True);ix=ix[sel];proj=np.full((H,W),np.nan,'f4');proj[Y[ix],X[ix]]=P[ix,0]
 gok=np.isfinite(proj);distance,inds=distance_transform_edt(~gok,return_indices=True);near=proj[tuple(inds)];consistent=(np.abs(near-orig)<np.maximum(65,.075*orig))&photo&(distance<=7)
 dense=orig.copy();knownAdjust=known&consistent;newAnchor=~known&consistent
 dense[knownAdjust]=.45*orig[knownAdjust]+.55*near[knownAdjust];dense[newAnchor]=near[newAnchor]
 np.savez_compressed(out/(v['id']+'-refined-private.npz'),depthX=dense,valid=known,alpha=photo,consensusSupport=consistent,directConsensus=gok,originalInferred=photo&~known)
 rows.append({'trainingAnchorId':v['id'],'initialAccepted':int(known.sum()),'directProjectedConsensusPixels':int(gok.sum()),'originalAcceptedAdjusted':int(knownAdjust.sum()),'priorInferredNowNearConsensus':int(newAnchor.sum()),'consensusCoverageWithin7px':int(consistent.sum()),'maxNearestPixelDistance':7,'medianChangeAdjustedM':float(np.median(np.abs(dense[consistent]-orig[consistent])))})
rep={'views':rows,'limits':'Visibility approximate z-buffer with prior source-depth agreement. Near-consensus fills remain inferred spatially; not new direct depth measurements. Finish shared surface merging and actual held-out validation.'};(out/'report.json').write_text(json.dumps(rep,indent=2));print(rep)
