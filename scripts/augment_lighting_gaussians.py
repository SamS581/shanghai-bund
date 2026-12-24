"""Warm-start high-res lighting model with missing training-only measured stereo seeds.
Existing trainable parameters are preserved; no holdout image/pose color used.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from photoreal_ply import export_ply
def main():
 p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('measured',type=Path);p.add_argument('manifest',type=Path);p.add_argument('out',type=Path);p.add_argument('--budget',type=int,default=100000);a=p.parse_args()
 f=np.load(a.model);d=np.load(a.measured);m=json.load(open(a.manifest));X=d['xyz'];RGB=d['rgb'].astype(np.float32)/255;cam=np.array([v['cameraWorldM'] for v in m['views'] if v['role']=='train'])-m['worldOriginM'];r=cKDTree(cam).query(X,workers=4)[0];dist=cKDTree(f['means']).query(X,workers=4)[0]
 # Points lacking a nearby learned center receive new surface seeds.
 keep=dist>np.maximum(.045,r*.006);ids=np.flatnonzero(keep)
 if len(ids)>a.budget:
  rng=np.random.default_rng(2026);score=np.minimum(dist[ids]/np.maximum(r[ids],.2),.2)+.004;ids=rng.choice(ids,a.budget,replace=False,p=score/score.sum())
 _,neigh=cKDTree(X).query(X[ids],k=7,workers=4);diff=X[neigh]-X[ids,None];cov=np.einsum('nki,nkj->nij',diff,diff)/7;val,A=np.linalg.eigh(cov);A=A[:,:,::-1].copy();A[:,:,2]*=np.sign(np.linalg.det(A))[:,None];scale=np.clip(np.sqrt(np.maximum(val[:,::-1],.00007))*.7,.008,.5);quat=Rotation.from_matrix(A).as_quat()[:,[3,0,1,2]]
 sh=np.zeros((len(ids),9,3),np.float32);sh[:,0]=(RGB[ids]-.5)/.28209479177387814
 add={'means':X[ids],'scales':np.log(scale),'quats':quat,'opacities':np.full(len(ids),-1.1,np.float32),'sh':sh};result={k:np.concatenate([f[k],add[k]]).astype(np.float32) for k in add};result['step']=f['step'];a.out.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(a.out,**result);export_ply(a.out,a.out.with_suffix('.ply'));rep={'initialTrained':len(f['means']),'measuredSeeds':len(X),'added':len(ids),'total':len(result['means']),'limits':'Measured seed augmentation, preserving all old parameters. Optimization and wholly withheld evaluation required.'};a.out.with_suffix('.json').write_text(json.dumps(rep,indent=2));print(rep)
if __name__=='__main__':main()
