"""Conservative improvement over wholesale tile replacement: preserve the
already validated legacy field, add train-only native points only in distinct
spatial gaps. Do not use holdout images to select points. Bound extra opacity
and covariance at gap edges to avoid double imagery."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from photoreal_ply import import_ply,export_ply
KEYS=['means','scales','quats','opacities','sh']
def load(p):
 with np.load(p) as f:return {k:f[k].copy() for k in KEYS}
def cat(parts):return {k:np.concatenate([q[k] for q in parts],axis=0) for k in KEYS}
def main():
 p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('dataset',type=Path);p.add_argument('merge',type=Path);p.add_argument('filtered',type=Path);p.add_argument('out',type=Path);p.add_argument('--tile',type=int,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 m=json.load(open(a.scene/'scene-manifest.json'));O=np.array(json.load(open(a.dataset/'manifest.json'))['worldOriginM']);origin=np.array(m['splat']['sceneOriginM']);tiles=[t for t in m['splat']['tiles'] if t['kind']=='near'];t=tiles[a.tile];name=t['id'];neighbors=[]
 for q in tiles[max(0,a.tile-1):a.tile+2]:
  d=load(a.merge/(q['id']+'.npz'));d['means']=(d['means']+np.array(q['originM'])-O).astype(np.float32)
  if q['id']==name:old=d
  else:neighbors.append(d)
 new=load(a.filtered);new['means']=(new['means']+origin-O).astype(np.float32);path=np.array(m['splat']['routePointsM']);distance=cKDTree(path[:,::2]).query((new['means']+O)[:,::2],workers=2)[0];oldTree=cKDTree(old['means']);gap,ix=oldTree.query(new['means'],workers=2)
 # Conservative geometric gap, relative to native resolution and old
 # Gaussian covariance. Retain old trained poses and no duplicate centers.
 oldScale=np.exp(old['scales'][ix]).max(1);newScale=np.exp(new['scales']).max(1);threshold=np.maximum(np.maximum(.20,distance*.012),np.minimum(oldScale*.75,.9));keep=(gap>threshold)&(gap<np.maximum(8.,distance*.12))
 new={k:v[keep] for k,v in new.items()};assert len(new['means'])>500
 op=1/(1+np.exp(-np.clip(new['opacities'],-20,20)));op*=np.clip((gap[keep]-threshold[keep])/(threshold[keep]+.12),.35,.90);new['opacities']=np.log(np.clip(op,1e-6,1-1e-6)/(1-np.clip(op,1e-6,1-1e-6))).astype(np.float32)
 core=cat([old,new]);combined=cat([*neighbors,core]);np.savez_compressed(a.out/'candidate.npz',**combined,step=np.array(0));core['means']=(core['means']+O-origin).astype(np.float32);np.savez_compressed(a.out/'core.npz',**core,step=np.array(0));export_ply(a.out/'core.npz',a.out/t['file'])
 r={'tile':name,'previousCore':len(old['means']),'newTrainSupportGapPoints':len(new['means']),'totalCore':len(core['means']),'limits':'Original trained field retained; only geometry-supported native gap points added with opacity taper. Independent holdout evaluation required.'};(a.out/'report.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
if __name__=='__main__':main()
