"""Suppress the unconstrained sky/water geometry of masked night RGB training.
Use only the prior measured skyline geometry, owner training stereo, and
seven training image masks. Covariance is bounded and supported by distinct
camera footprints. Old unseen skyline remains where no trained support exists.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from photoreal_ply import export_ply
KEYS=['means','scales','quats','opacities','sh']
def main():
 p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('baseline',type=Path);p.add_argument('dataset',type=Path);p.add_argument('measured',type=Path);p.add_argument('out',type=Path);p.add_argument('--tight-masks',type=Path);p.add_argument('--stereo',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1)
 m=json.load(open(a.dataset/'manifest.json'));O=np.array(m['worldOriginM']);rows=[v for v in m['views'] if v.get('role','train')=='train'];assert len(rows)>=4; assert all(v.get('role','train')=='train' for v in rows) if all('role' in v for v in m['views']) else True
 f=np.load(a.model);old=np.load(a.baseline);measured=np.load(a.measured);xyz=f['means'];P=xyz+O;N=len(P);oldxyz=old['means'];meas=measured['xyz'][measured['otherDepthMaps']>=2]-O
 C=np.array([v['cameraWorldM'] for v in rows])-O;r=cKDTree(C).query(xyz,workers=4)[0];d0=cKDTree(oldxyz).query(xyz,workers=4)[0];d1=cKDTree(meas).query(xyz,workers=4)[0]
 near=(d0<np.maximum(8,r*.022))|(d1<np.maximum(5,r*.017))
 world=(P[:,0]>300)&(P[:,0]<2650)&(P[:,1]>-5.5)&(P[:,1]<660)&(abs(P[:,2])<1700)
 op=1/(1+np.exp(-np.clip(f['opacities'],-20,20)));scale=np.exp(f['scales']);cap=np.maximum(.65,r*(.0048 if a.tight_masks else .0065));ratio=np.minimum(1,cap/np.maximum(scale.max(1),1e-9));scale*=ratio[:,None];q=f['quats']/np.maximum(np.linalg.norm(f['quats'],axis=1,keepdims=True),1e-8);rot=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix().astype(np.float32);cov=(rot*scale[:,None,:])@((rot*scale[:,None,:]).transpose(0,2,1))
 visible=np.zeros(N,np.uint8);center=np.zeros(N,np.uint8);foot=np.zeros(N,np.float32)
 for v in rows:
  W,H=v['size'];K=np.asarray(v['K']);R=Rotation.from_quat(np.asarray(v['quatWXYZ'])[[1,2,3,0]]).as_matrix().astype(np.float32);t=np.array(v['translation'],np.float32);pc=xyz@R.T+t;z=pc[:,2];ux=np.rint(pc[:,0]/np.maximum(z,.1)*K[0,0]+K[0,2]).astype(int);uy=np.rint(pc[:,1]/np.maximum(z,.1)*K[1,1]+K[1,2]).astype(int);ix=np.flatnonzero(near&world&(z>150)&(z<2500)&(ux>=0)&(ux<W)&(uy>=0)&(uy<H))
  mask=np.asarray(Image.open((a.tight_masks or a.dataset)/'train/masks'/(v['name']+'.png')).convert('L'))>128;u=ux[ix];w=uy[ix];x,y,z=pc[ix].T;J=np.zeros((len(ix),2,3),np.float32);J[:,0,0]=K[0,0]/z;J[:,0,2]=-K[0,0]*x/z**2;J[:,1,1]=K[1,1]/z;J[:,1,2]=-K[1,1]*y/z**2;J=J@R
  A=J@cov[ix]@J.transpose(0,2,1);val,axes=np.linalg.eigh(A);offset=axes*np.sqrt(np.maximum(val,1e-5))[:,None,:]*1.5;yes=mask[w,u];acc=yes.astype(np.float32)
  for j in range(2):
   for sign in [-1,1]:
    uu=np.rint(u+sign*offset[:,0,j]).astype(int);ww=np.rint(w+sign*offset[:,1,j]).astype(int);k=(uu>=0)&(uu<W)&(ww>=0)&(ww<H);acc[k]+=mask[ww[k],uu[k]]
  visible[ix]+=1;center[ix]+=yes;foot[ix]+=acc/5;print('support',v['name'],int(yes.sum()),flush=True)
 support=center/np.maximum(visible,1);footR=foot/np.maximum(visible,1)
 keep=near&world&(op>.012)&(center>=2)&(support>.30)&(footR>(.30 if a.tight_masks else .24))
 keep|=near&world&(op>.012)&(center>=1)&(visible<=2)&(d0<2.5)&(footR>.35)
 out={k:f[k][keep].copy() for k in KEYS};out['scales']=np.log(np.maximum(scale[keep],1e-8));shrink=keep&(footR<.65);out['scales'][shrink[keep]]+=np.log(.7)
 # Old field outside the newly observed part of the skyline is retained by
 # measuring new point support, preventing disappearance elsewhere on the route.
 dd=cKDTree(out['means']).query(oldxyz,workers=4)[0];oldC=cKDTree(C).query(oldxyz,workers=4)[0];other=dd>np.maximum(3.2,oldC*.004)
 # Do not re-add old sky/water halo fragments or points outside physical bounds.
 oldP=oldxyz+O;other&=(oldP[:,1]>-5.5)&(oldP[:,1]<660)&(oldP[:,0]>300)
 oldVotedContradiction=np.zeros(len(oldxyz),np.uint8);oldSky=np.zeros(len(oldxyz),np.uint8)
 if a.tight_masks and a.stereo:
  for i,v in enumerate(rows):
   R0=Rotation.from_quat(np.asarray(v['quatWXYZ'])[[1,2,3,0]]).as_matrix().astype(np.float32);t0=np.array(v['translation'],np.float32);pc0=oldxyz@R0.T+t0;z=pc0[:,2];W,H=v['size'];K=np.array(v['K']);u=np.rint(pc0[:,0]/np.maximum(z,.1)*K[0,0]+K[0,2]).astype(int);w=np.rint(pc0[:,1]/np.maximum(z,.1)*K[1,1]+K[1,2]).astype(int);ix=np.flatnonzero(other&(z>150)&(u>=0)&(u<W)&(w>=0)&(w<H))
   broad=np.asarray(Image.open(a.dataset/'train/masks'/(v['name']+'.png')).convert('L'))>128;tight=np.asarray(Image.open(a.tight_masks/'train/masks'/(v['name']+'.png')).convert('L'))>128;oldSky[ix]+=broad[w[ix],u[ix]]&~tight[w[ix],u[ix]]
   d=np.load(a.stereo/f'depth-{i}.npz');K0=d['K'];x0,y0,_,_=d['roi'];px=np.rint(pc0[:,0]/np.maximum(z,.1)*K0[0,0]+K0[0,2]-x0).astype(int);py=np.rint(pc0[:,1]/np.maximum(z,.1)*K0[1,1]+K0[1,2]-y0).astype(int);h0,w0=d['depth'].shape;ix=np.flatnonzero(other&(z>150)&(px>=0)&(px<w0)&(py>=0)&(py<h0));u0=px[ix];v0=py[ix];support=d['valid'][v0,u0]&(d['agree'][v0,u0]>=2);oldVotedContradiction[ix]+=support&(abs(z[ix]-d['depth'][v0,u0])>np.maximum(14,z[ix]*.04))
  other&=(oldVotedContradiction<2)&(oldSky<3)
 merged={k:np.concatenate([out[k],old[k][other]]) for k in KEYS};np.savez_compressed(a.out/'pruned-day.npz',**merged,step=np.array(0));export_ply(a.out/'pruned-day.npz',a.out/'pruned-day.ply')
 report={'input':N,'physicalReject':int((~world).sum()),'priorOrStereoUnsupported':int((~near).sum()),'covarianceCapped':int((ratio<1).sum()),'learnedRetained':int(keep.sum()),'learnedRemoved':int((~keep).sum()),'boundaryCovarianceShrunk':int(shrink.sum()),'oldRetainedOutsideNewSupport':int(other.sum()),'legacyDepthContradicted':int((oldVotedContradiction>=2).sum()),'legacySkyContradicted':int((oldSky>=3).sum()),'tightMasks':bool(a.tight_masks),'final':len(merged['means']),'limits':'Masks and geometric proximity derived from training data only; no holdout images read. Old unobserved field remains estimated. Validate owner color and independent promenade views.'};(a.out/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
