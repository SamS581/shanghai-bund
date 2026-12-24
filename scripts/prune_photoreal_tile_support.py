"""Training-only semantic and covariance support for joint-tile integration.
Distinct source panorama votes prevent one repeated crop from authorizing
a floating splat. Held-out alpha is not read in this filter."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from photoreal_ply import export_ply
import train_photoreal_adaptive as base
KEYS=['means','scales','quats','opacities','sh']
def main():
 p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('dataset',type=Path);p.add_argument('out',type=Path);p.add_argument('--origin',nargs=3,type=float,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 m=json.load(open(a.dataset/'manifest.json'));o=np.array(m['worldOriginM']);diff=np.array(a.origin)-o
 f=np.load(a.model);data={k:f[k].copy() for k in KEYS};xyz=(data['means']+diff).astype(np.float32);n=len(xyz);size=m['size'];fx=size/2/np.tan(np.deg2rad(m['fovDegrees']/2))
 seeds,_=base.read_seed(a.dataset/'train/sparse/0/points3D.ply');sd=cKDTree(seeds).query(xyz,workers=4)[0]
 C=np.array([v['cameraWorldM'] for v in m['views'] if v['role']=='train'])-o;cams=np.unique(C,axis=0);r=cKDTree(cams).query(xyz,workers=4)[0]
 # Bound overly broad kernels relative to spatial sampling resolution.
 scale=np.exp(data['scales']);cap=np.maximum(.07,r*.018);ratio=np.minimum(1,cap/np.maximum(scale.max(1),1e-8));capped=int((ratio<1).sum());scale*=ratio[:,None];data['scales']=np.log(np.maximum(scale,1e-9))
 q=data['quats']/np.maximum(np.linalg.norm(data['quats'],axis=1,keepdims=True),1e-8);rot=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix().astype(np.float32);cov=(rot*scale[:,None,:])@((rot*scale[:,None,:]).transpose(0,2,1))
 groups={}
 for v in m['views']:
  if v['role']=='train':groups.setdefault(v['photoId'],[]).append(v)
 assert not set(groups)&{v['photoId'] for v in m['views'] if v['role']=='holdout'}
 visible=np.zeros(n,np.uint16);inside=np.zeros(n,np.uint16);foot=np.zeros(n,np.float32)
 for id,rows in groups.items():
  vis=np.zeros(n,bool);hit=np.zeros(n,bool);fp=np.zeros(n,np.float32)
  for row in rows:
   R=Rotation.from_quat(np.asarray(row['quatWXYZ'])[[1,2,3,0]]).as_matrix().astype(np.float32);t=np.asarray(row['translation'],np.float32);pc=xyz@R.T+t;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.05)*fx+size/2-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.05)*fx+size/2-.5).astype(int)
   ix=np.flatnonzero((z>.4)&(z<160)&(u>=0)&(u<size)&(v>=0)&(v<size));u0=u[ix];v0=v[ix];im=Image.open(a.dataset/'train/images'/row['name'])
   if 'A' in im.getbands():alpha=np.asarray(im.getchannel('A'))>128
   else:
    maskpath=a.dataset/'train/masks'/(Path(row['name']).stem+'.png')
    if not maskpath.exists():maskpath=a.dataset/'train/masks'/(row['name']+'.png')
    alpha=np.asarray(Image.open(maskpath).convert('L'))>128
   X,Y,Z=pc[ix].T;J=np.zeros((len(ix),2,3),np.float32);J[:,0,0]=fx/Z;J[:,0,2]=-fx*X/Z**2;J[:,1,1]=fx/Z;J[:,1,2]=-fx*Y/Z**2;J=J@R
   A=J@cov[ix]@J.transpose(0,2,1);val,axes=np.linalg.eigh(A);offset=axes*np.sqrt(np.maximum(val,1e-4))[:,None,:]*1.75
   yes=alpha[v0,u0];acc=yes.astype(np.float32)
   for j in range(2):
    for sign in [-1,1]:
     uu=np.rint(u0+sign*offset[:,0,j]).astype(int);vv=np.rint(v0+sign*offset[:,1,j]).astype(int);ok=(uu>=0)&(uu<size)&(vv>=0)&(vv<size);acc[ok]+=alpha[vv[ok],uu[ok]]
   vis[ix]=True;hit[ix]|=yes;fp[ix]=np.maximum(fp[ix],acc/5)
  visible+=vis;inside+=hit;foot+=fp;print(id,int(hit.sum()),flush=True)
 ratio=inside/np.maximum(visible,1);footRatio=foot/np.maximum(visible,1)
 close=sd<np.maximum(.22,r*.022);veryClose=sd<np.maximum(.12,r*.012)
 # Require either strong near evidence or distinct-photo support with a
 # conservative geometric proximity bound. Suppress unsupported large halos.
 keep=(inside>=2)&(ratio>.20)&(footRatio>.16)&close
 keep|=(inside>=1)&(ratio>.12)&veryClose&(footRatio>.10)
 shrink=keep&(footRatio<.60);data['scales'][shrink]+=np.log(.75)
 kept={k:v[keep] for k,v in data.items()};np.savez_compressed(a.out/'pruned-core.npz',**kept,step=np.array(0));export_ply(a.out/'pruned-core.npz',a.out/'near-10.ply')
 report={'input':n,'kept':int(keep.sum()),'removed':int((~keep).sum()),'covarianceCapped':capped,'covarianceShrunk':int(shrink.sum()),'trainingPanoramas':len(groups),'nearSeedSupport':int(close.sum()),'limits':'Heuristic train-only support. Masks are conditioned on training stereo geometry, potentially omit valid occluded objects. Compare withheld visuals before promotion.'};(a.out/'support-report.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':main()
