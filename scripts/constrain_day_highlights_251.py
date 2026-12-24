"""Training-only day field highlight/sky-leak constraint.
Reduce broad splats near inconsistent masks and view-dependent excess color
where true observed training material has stable chroma/luminance."""
import argparse,json,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from photoreal_ply import export_ply
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('field',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1)
m=json.load(open(a.dataset/'manifest.json'));f=np.load(a.field);keys=['means','scales','quats','opacities','sh'];D={k:f[k].copy() for k in keys};P=D['means'];N=len(P);rgb=np.clip(.5+D['sh'][:,0]*.2820947918,0,1);lum=rgb.mean(-1);S=np.exp(D['scales']);rot=Rotation.from_quat(D['quats'][:,[1,2,3,0]]).as_matrix().astype(np.float32)
cov=(rot*S[:,None,:])@(rot*S[:,None,:]).transpose(0,2,1);vis=np.zeros(N,np.int16);hit=vis.copy();safeHit=vis.copy();maxSigma=np.zeros(N,np.float32);col=np.zeros((N,3),np.float32);sq=col.copy();foot=np.zeros(N,np.float32);lim=np.ones(N,np.float32)
for q in [v for v in m['views'] if v['role']=='train']:
 w,h=q['size'];K=np.array(q['K']);R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix().astype(np.float32);t=np.array(q['translation'],np.float32);pc=P@R.T+t;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*K[0,0]+K[0,2]).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.1)*K[1,1]+K[1,2]).astype(int);ix=np.flatnonzero((z>100)&(u>=0)&(u<w)&(v>=0)&(v<h));uu=u[ix];vv=v[ix]
 mask=np.asarray(Image.open(a.dataset/'train/masks'/(Path(q['name']).stem+'.png')).convert('L'))>128;dist=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,3);yes=mask[vv,uu];good=dist[vv,uu]>2.0;vis[ix]+=1;hit[ix]+=yes;safeHit[ix]+=good
 im=np.asarray(Image.open(a.dataset/'train/images'/q['name']).convert('RGB'),np.float32)/255;r=im[vv,uu];col[ix]+=r*good[:,None];sq[ix]+=r*r*good[:,None]
 X,Y,Z=pc[ix].T;J=np.zeros((len(ix),2,3),np.float32);J[:,0,0]=K[0,0]/Z;J[:,0,2]=-K[0,0]*X/Z**2;J[:,1,1]=K[1,1]/Z;J[:,1,2]=-K[1,1]*Y/Z**2;J=J@R;val,axis=np.linalg.eigh(J@cov[ix]@J.transpose(0,2,1));std=np.sqrt(np.maximum(val,1e-4));sig=std[:,1];maxSigma[ix]=np.maximum(maxSigma[ix],sig);off=axis*std[:,None,:]*2;acc=yes.astype(np.float32)
 for j in range(2):
  for sign in [-1,1]:
   u1=np.rint(uu+sign*off[:,0,j]).astype(int);v1=np.rint(vv+sign*off[:,1,j]).astype(int);inside=(u1>=0)&(u1<w)&(v1>=0)&(v1<h);acc[inside]+=mask[v1[inside],u1[inside]]
 foot[ix]+=acc/5;bound=dist[vv,uu]/np.maximum(1.5*sig,.01);marg=yes&(sig>2.5)&(bound<1);lim[ix[marg]]=np.minimum(lim[ix[marg]],np.maximum(.25,bound[marg]))
avg=col/np.maximum(safeHit,1)[:,None];var=np.maximum(sq/np.maximum(safeHit,1)[:,None]-avg*avg,0);sd=np.sqrt(var.mean(-1));ratio=hit/np.maximum(vis,1);foot/=np.maximum(vis,1)
# No private heldout colors or camera used for these rules.
prior=np.load(a.dataset/'old-day.npz');dprior=cKDTree(prior['means']).query(P,workers=2)[0];broad=maxSigma>2.8;bright=lum>.72
reject=(vis>=5)&(ratio<.36)&(foot<.3)&(dprior>1.2)
reject|=bright&broad&(vis>=4)&(foot<.62)&(safeHit<3)&(dprior>1.0)
consensus=(safeHit>=4)&(ratio>.55)&(sd<.18);err=lum-avg.mean(-1);high=consensus&(err>.14)&(lum>.62)&~reject
# Correct excessive view-independent brightness, limit high-order view color amplitude.
blend=np.clip((err-.10)*2.5,0,.85);D['sh'][high,0]=D['sh'][high,0]*(1-blend[high,None])+((avg[high]-.5)/.2820947918)*blend[high,None]
shAmp=np.sqrt(np.square(D['sh'][:,1:]).sum((1,2)));unstable=consensus&(shAmp>.75)&(maxSigma>1.5)&~reject
factor=np.ones(N,np.float32);factor[unstable]=np.maximum(.20,np.minimum(.8,.65/shAmp[unstable]));factor[high]=np.minimum(factor[high],.45);D['sh'][:,1:]*=factor[:,None,None]
shrink=np.ones(N,np.float32);risky=(vis>=4)&broad&(foot<.80);shrink[risky]=np.minimum(lim[risky],np.minimum(1,3.5/np.maximum(maxSigma[risky],.01)));D['scales']+=np.log(np.maximum(.25,shrink))[:,None]
D={k:v[~reject] for k,v in D.items()};np.savez_compressed(a.out/'candidate.npz',**D,step=f['step']);export_ply(a.out/'candidate.npz',a.out/'shared-far-day-constrained-251.ply')
rep={'input':N,'final':len(D['means']),'rejected':int(reject.sum()),'highlightCorrected':int(high.sum()),'angularColorLimited':int((factor<.99).sum()),'covarianceReduced':int((shrink<.99).sum()),'limits':'Training-only per-view masks and static color consensus. No holdout input.'};json.dump(rep,open(a.out/'report.json','w'),indent=2);print(rep)
