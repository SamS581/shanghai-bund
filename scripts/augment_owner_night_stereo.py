"""Warm-start measured night skyline gaps from independently corroborated
owner stereo, preserving all prior learned Gaussian parameters. Conservative
new points near shared geographic geometry only; do not fill invented shapes."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from photoreal_ply import export_ply
def main():
 p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('measured',type=Path);p.add_argument('manifest',type=Path);p.add_argument('out',type=Path);p.add_argument('--budget',type=int,default=40000);a=p.parse_args()
 f=np.load(a.model);m=json.load(open(a.manifest));O=np.array(m['worldOriginM']);d=np.load(a.measured);X=(d['xyz']-O).astype(np.float32);rgb=d['rgb'].astype(np.float32)/255;v=d['otherDepthMaps'];C=np.array([q['cameraWorldM'] for q in m['views'] if q['role']=='train'])-O;dist=cKDTree(f['means']).query(X,workers=4)[0];r=cKDTree(C).query(X,workers=4)[0]
 # Relative depth consistency and absolute scene proximity are distinct.
 # Refuse disconnected distant artifacts and very uncertain far-depth samples.
 keep=(v>=2)&(r<2000)&(dist>np.maximum(1.8,r*.003))&(dist<np.maximum(16,r*.030));P=X[keep];col=rgb[keep];sup=v[keep];g=dist[keep];assert len(P)>1000
 # ~0.8 m voxels deduplicate multiple measured views; choose robust mean.
 key=np.floor(P/.8).astype(np.int32);_,inv=np.unique(key,axis=0,return_inverse=True);n=np.bincount(inv);w=sup.astype(np.float32);den=np.bincount(inv,weights=w);xyz=np.column_stack([np.bincount(inv,weights=P[:,i]*w)/den for i in range(3)]);colors=np.column_stack([np.bincount(inv,weights=col[:,i]*w)/den for i in range(3)]);gap=np.bincount(inv,weights=g*w)/den
 if len(xyz)>a.budget:
  rng=np.random.default_rng(2026);weight=np.clip(gap,2,18);ix=rng.choice(len(xyz),a.budget,replace=False,p=weight/weight.sum());xyz=xyz[ix];colors=colors[ix]
 # Shape comes from nearby measured samples, not image-plane discs.
 dd,idx=cKDTree(P).query(xyz,k=min(9,len(P)),workers=4);delta=P[idx]-xyz[:,None];cov=np.einsum('nki,nkj->nij',delta,delta)/idx.shape[1];val,A=np.linalg.eigh(cov);A=A[:,:,::-1].copy();A[:,:,2]*=np.sign(np.linalg.det(A))[:,None];sc=np.clip(np.sqrt(np.maximum(val[:,::-1],.018))*.68,.15,2.6);q=Rotation.from_matrix(A).as_quat()[:,[3,0,1,2]];sh=np.zeros((len(xyz),9,3),np.float32);sh[:,0]=(colors-.5)/.28209479177387814
 add={'means':xyz,'scales':np.log(sc),'quats':q,'opacities':np.full(len(xyz),-.8,np.float32),'sh':sh};merged={k:np.concatenate([f[k],add[k]]).astype(np.float32) for k in add};merged['step']=f['step'];a.out.mkdir(exist_ok=True,parents=True);np.savez_compressed(a.out/'warmstart.npz',**merged);export_ply(a.out/'warmstart.npz',a.out/'init.ply')
 report={'prior':len(f['means']),'crossSupportedMeasured':len(X),'nearSharedGapCandidates':int(keep.sum()),'newVoxelSeeds':len(xyz),'total':len(merged['means']),'newSeedRangeMedianM':float(np.median(cKDTree(C).query(xyz,workers=4)[0])),'limits':'Actual measured owner stereo, >=2 independent corroborating depth maps, geographically close to existing shared field and >1.8m gap. No heldout RGB used. New geometry requires novel-view evaluation.'};(a.out/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
