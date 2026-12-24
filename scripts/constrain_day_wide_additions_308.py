"""Preserve the entire selected day model. Add only independently measured,
training-support-gated new surface Gaussians from the GPU wide-day candidate.
This deliberately avoids global retraining regressions and sky/shoreline halos."""
import argparse,json,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from photoreal_ply import import_ply,export_ply
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('old',type=Path);p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True);cv2.setNumThreads(1)
m=json.load(open(a.dataset/'manifest.json'));import_ply(a.raw,a.out/'raw.npz');f=np.load(a.out/'raw.npz');old=np.load(a.old);seed=np.load(a.dataset/'new-seeds.npz');keys=['means','scales','quats','opacities','sh'];D={k:f[k].copy() for k in keys};P=D['means'];n=len(P);O=np.array(m['worldOriginM']);oldGap=cKDTree(old['means']).query(P,workers=3)[0];seedGap=cKDTree(seed['means']).query(P,workers=3)[0];op=1/(1+np.exp(-np.clip(D['opacities'],-20,20)));sc=np.exp(D['scales']);use=(oldGap>1.25)&(seedGap<4.5)&(op>.02)&(P[:,0]>120)&(sc.max(1)<14)&np.isfinite(sc).all(1)
ix=np.flatnonzero(use);D={k:v[ix] for k,v in D.items()};P=D['means'];sc=np.exp(D['scales']);n0=len(P);q=D['quats']/np.maximum(np.linalg.norm(D['quats'],axis=1,keepdims=True),1e-8);R0=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix().astype('f4');cov=(R0*sc[:,None,:])@((R0*sc[:,None,:]).transpose(0,2,1))
vis=np.zeros(n0,'u2');hit=np.zeros(n0,'u2');foot=np.zeros(n0,'f4');col=np.zeros((n0,3),'f4');col2=col.copy();maxSigma=np.zeros(n0,'f4')
for v in m['views']:
 assert v['role']=='train';w,h=v['size'];K=np.array(v['K']);R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix().astype('f4');t=np.array(v['translation'],'f4');pc=P@R.T+t;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*K[0,0]+K[0,2]).astype(int);y=np.rint(pc[:,1]/np.maximum(z,.1)*K[1,1]+K[1,2]).astype(int);i=np.flatnonzero((z>180)&(z<2500)&(u>=0)&(u<w)&(y>=0)&(y<h));mask=np.asarray(Image.open(a.dataset/'train/masks'/(Path(v['name']).stem+'.png')).convert('L'))>200
 good=mask[y[i],u[i]];vis[i]+=1;hit[i]+=good;im=np.asarray(Image.open(a.dataset/'train/images'/v['name']).convert('RGB'),np.float32)/255;ii=i[good];rgb=im[y[ii],u[ii]];col[ii]+=rgb;col2[ii]+=rgb*rgb
 X,Y,Z=pc[i].T;J=np.zeros((len(i),2,3),'f4');J[:,0,0]=K[0,0]/Z;J[:,0,2]=-K[0,0]*X/Z**2;J[:,1,1]=K[1,1]/Z;J[:,1,2]=-K[1,1]*Y/Z**2;J=J@R;ev,axis=np.linalg.eigh(J@cov[i]@J.transpose(0,2,1));sig=np.sqrt(np.maximum(ev,1e-4));maxSigma[i]=np.maximum(maxSigma[i],sig[:,1]);off=axis*sig[:,None,:]*1.5;acc=good.astype('f4')
 for k in range(2):
  for sn in [-1,1]:
   U=np.rint(u[i]+sn*off[:,0,k]).astype(int);Y=np.rint(y[i]+sn*off[:,1,k]).astype(int);ok=(U>=0)&(U<w)&(Y>=0)&(Y<h);acc[ok]+=mask[Y[ok],U[ok]]
 foot[i]+=acc/5
ratio=hit/np.maximum(vis,1);foot/=np.maximum(vis,1);avg=col/np.maximum(hit,1)[:,None];sd=np.sqrt(np.maximum(col2/np.maximum(hit,1)[:,None]-avg*avg,0).mean(1));keep=(hit>=3)&(ratio>=.38)&(foot>=.44)&(sd<.25)
# Restrict projected support to bounded, not oversized points. Use source
# consensus color to limit high luminance/view-dependent halos.
scale=np.minimum(1.,4./np.maximum(maxSigma,.01));D['scales']+=np.log(np.maximum(.2,scale))[:,None];dc=np.clip(.5+D['sh'][:,0]*.2820947918,0,1);target=np.clip(dc,avg-.12,avg+.12);D['sh'][:,0]=(target-.5)/.2820947918;D['sh'][:,1:]*=.65
D['opacities']=np.clip(D['opacities'],-4,0.65);add={k:v[keep] for k,v in D.items()};out={k:np.concatenate([old[k],add[k]],axis=0) for k in keys};np.savez_compressed(a.out/'candidate.npz',**out,step=np.array(0));np.savez_compressed(a.out/'additions.npz',**add,step=np.array(0));export_ply(a.out/'candidate.npz',a.out/'shared-far-day-wide-308.ply')
report={'raw':len(f['means']),'geometryEligible':n0,'acceptedNew':len(add['means']),'preservedOld':len(old['means']),'finalCount':len(out['means']),'trainViews':len(m['views']),'limits':'All old records byte-identical in NPZ. Only new support-gated measured-neighborhood records added. Training mask consistency, capped covariance and bounded observed source color; verify actual heldout and visual integration. Private source photos not distributed.'};(a.out/'report.json').write_text(json.dumps(report,indent=2));print(report)
