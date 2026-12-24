"""Training-only silhouette/covariance filter for dark skyline halos.
Assess projected footprint, not only center. An optional candidate evaluated
against frozen whole-photo holdouts before promotion.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path);p.add_argument('--views',type=int,default=72);a=p.parse_args()
 m=json.load(open(a.dataset/'manifest.json'));rows=sorted([v for v in m['views'] if v['role']=='train'],key=lambda v:v['cameraWorldM'][2]);rows=[rows[i] for i in np.linspace(0,len(rows)-1,min(a.views,len(rows)),dtype=int)];assert not {r['photoId'] for r in rows}&{r['photoId'] for r in m['views'] if r['role']=='holdout'}
 f=np.load(a.model);xyz=f['means'];N=m['size'];fx=N/2/np.tan(np.deg2rad(m['fovDegrees']/2));n=len(xyz)
 scale=np.exp(f['scales']);q=f['quats']/np.maximum(np.linalg.norm(f['quats'],axis=1,keepdims=True),1e-8);rot=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix().astype(np.float32);cov=(rot*scale[:,None,:])@((rot*scale[:,None,:]).transpose(0,2,1));rgb=np.clip(.5+f['sh'][:,0]*.28209479177387814,0,1);dark=rgb.mean(-1)<.18
 visible=np.zeros(n,np.uint16);inside=np.zeros(n,np.uint16);support=np.zeros(n,np.float32);edge=np.zeros(n,np.uint16)
 for row in rows:
  quat=np.array(row['quatWXYZ']);R=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix().astype(np.float32);t=np.array(row['translation'],np.float32);pc=xyz@R.T+t;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*fx+N/2-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.1)*fx+N/2-.5).astype(int)
  k=(z>50)&(u>=0)&(u<N)&(v>=0)&(v<N);ix=np.flatnonzero(k);u0=u[ix];v0=v[ix];alpha=np.asarray(Image.open(a.dataset/'train/images'/row['name']).getchannel('A'))>128
  # Project axis direction using first-order perspective Jacobian; sample
  # sigma-scale footprint from covariance in image coordinates.
  X,Y,Z=pc[ix].T;J=np.zeros((len(ix),2,3),np.float32);J[:,0,0]=fx/Z;J[:,0,2]=-fx*X/Z**2;J[:,1,1]=fx/Z;J[:,1,2]=-fx*Y/Z**2;J=J@R
  A=J@cov[ix]@J.transpose(0,2,1);val,axes=np.linalg.eigh(A);offset=axes*np.sqrt(np.maximum(val,1.e-4))[:,None,:]*1.75
  yes=alpha[v0,u0];visible[ix]+=1;inside[ix]+=yes;acc=yes.astype(np.float32)
  for j in range(2):
   for s in [-1,1]:
    uu=np.rint(u0+s*offset[:,0,j]).astype(int);vv=np.rint(v0+s*offset[:,1,j]).astype(int);ok=(uu>=0)&(uu<N)&(vv>=0)&(vv<N);acc[ok]+=alpha[vv[ok],uu[ok]]
  support[ix]+=acc/5.;edge[ix]+=(acc<4)&yes
 ratio=inside/np.maximum(visible,1);foot=support/np.maximum(visible,1);edgeRatio=edge/np.maximum(inside,1)
 above=xyz[:,1]>12;reject=(visible>=8)&((ratio<.27)|(dark&above&((ratio<.63)|(foot<.52))))
 shrink=(visible>=8)&dark&above&~reject&(edgeRatio>.35)&(foot<.86)
 keep=~reject;out={k:f[k][keep].copy() for k in ['means','scales','quats','opacities','sh']};out['scales'][shrink[keep]]+=np.log(.60)
 np.savez_compressed(a.out,**out,step=f['step'])
 rep={'input':n,'kept':int(keep.sum()),'removed':int(reject.sum()),'removedDark':int((reject&dark).sum()),'darkEdgeCovarianceShrunk':int(shrink.sum()),'trainViews':len(rows),'limits':'Projected sigma-footprint support on training-only, support-conditioned silhouettes. Does not prove physical geometry or occlusion; candidate only.'};a.out.with_suffix('.json').write_text(json.dumps(rep,indent=2));print(rep)
if __name__=='__main__':main()
