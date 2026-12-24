"""Constrain adaptive longitudinal Gaussian model to training-only measured
seed neighborhoods, source masks and physical scale. Retain unsupported
holes rather than guessing missing buildings."""
import argparse,json,numpy as np,cv2
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from PIL import Image
from photoreal_ply import import_ply,export_ply
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1)
m=json.load(open(a.dataset/'manifest.json'));O=np.asarray(m['worldOriginM']);import_ply(a.raw,a.out/'raw.npz');f=np.load(a.out/'raw.npz');init=np.load(a.dataset/'initial.npz');prior={'means':np.concatenate([np.load('longitudinal-native-252/old-far.npz')['means'],np.load('longitudinal-native-252/constrained/candidate.npz')['means']])};keys=['means','scales','quats','opacities','sh'];D={k:f[k].copy() for k in keys};P=D['means'];n=len(P);xyz=P+O;near=cKDTree(init['means']).query(P,workers=3)[0];existing=cKDTree(prior['means']).query(P,workers=3)[0]
vis=np.zeros(n,np.int16);hit=vis.copy();strictHit=vis.copy();foot=np.zeros(n,np.float32);sigmax=np.zeros(n,np.float32);lim=np.ones(n,np.float32);colors=np.zeros((n,3),np.float32);sq=colors.copy();sc=np.exp(D['scales']);R0=Rotation.from_quat(D['quats'][:,[1,2,3,0]]).as_matrix().astype(np.float32);cov=(R0*sc[:,None,:])@(R0*sc[:,None,:]).transpose(0,2,1);C=np.clip(.5+D['sh'][:,0]*.2820947918,0,1)
for q in m['views']:
 assert q['role']=='train';w,h=q['size'];fx,fy,cx,cy=m['intrinsics'];R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix().astype(np.float32);pc=P@R.T+np.array(q['translation'],np.float32);z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*fx+cx).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.1)*fy+cy).astype(int);idx=np.flatnonzero((z>50)&(u>=0)&(u<w)&(v>=0)&(v<h));uu=u[idx];vv=v[idx]
 im=np.asarray(Image.open(a.dataset/'train/images'/q['name']).convert('RGBA'));mask=im[...,3]>128;dist=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,3);safe=cv2.dilate(mask.astype(np.uint8),np.ones((7,7),np.uint8))>0;yes=safe[vv,uu];strict=dist[vv,uu]>2;vis[idx]+=1;hit[idx]+=yes;strictHit[idx]+=strict
 rgb=im[vv,uu,:3].astype(np.float32)/255;colors[idx]+=rgb*strict[:,None];sq[idx]+=rgb*rgb*strict[:,None]
 X,Y,Z=pc[idx].T;J=np.zeros((len(idx),2,3),np.float32);J[:,0,0]=fx/Z;J[:,0,2]=-fx*X/Z**2;J[:,1,1]=fy/Z;J[:,1,2]=-fy*Y/Z**2;J=J@R;val,V=np.linalg.eigh(J@cov[idx]@J.transpose(0,2,1));std=np.sqrt(np.maximum(val,1e-4));sigma=std[:,1];sigmax[idx]=np.maximum(sigmax[idx],sigma);offset=V*std[:,None,:]*1.6;acc=yes.astype(np.float32)
 for j in range(2):
  for sign in [-1,1]:
   u1=np.rint(uu+sign*offset[:,0,j]).astype(int);v1=np.rint(vv+sign*offset[:,1,j]).astype(int);good=(u1>=0)&(u1<w)&(v1>=0)&(v1<h);acc[good]+=safe[v1[good],u1[good]]
 foot[idx]+=acc/5;bound=dist[vv,uu]/np.maximum(sigma*1.5,.01);bad=(sigma>3)&strict&(bound<1);lim[idx[bad]]=np.minimum(lim[idx[bad]],np.maximum(.25,bound[bad]))
ratio=hit/np.maximum(vis,1);foot/=np.maximum(vis,1);avg=colors/np.maximum(strictHit,1)[:,None];sd=np.sqrt(np.maximum(sq/np.maximum(strictHit,1)[:,None]-avg*avg,0).mean(-1));op=1/(1+np.exp(-D['opacities']));maxscale=sc.max(-1)
reject=(near>np.maximum(5,1.25*maxscale))|(near>13)|(existing<1.2)|((xyz[:,2]>=-225)&(xyz[:,2]<=315)&(xyz[:,0]<180))|(op<.01)|(xyz[:,1]<-5.7)|(xyz[:,1]>48)
reject|=(vis>=5)&(ratio<.24)&(foot<.3)
reject|=(strictHit<2)&(near>3)&(vis>=5)&(ratio<.5)
reject|=(maxscale>6)&(foot<.7)&(near>2)
# Physical edge-constrained projection and stable measured training color.
shrink=np.ones(n,np.float32);risk=(vis>=5)&(sigmax>3)&(foot<.80);shrink[risk]=np.minimum(lim[risk],np.minimum(1,3.8/np.maximum(sigmax[risk],.01)));shrink=np.minimum(shrink,np.minimum(1,4.5/np.maximum(maxscale,.01)));D['scales']+=np.log(np.maximum(.22,shrink))[:,None]
bright=(C.mean(-1)-avg.mean(-1)>.20)|(avg.mean(-1)-C.mean(-1)>.24);fix=(strictHit>=5)&(sd<.17)&(ratio>.60)&bright&~reject
D['sh'][fix,0]=.4*D['sh'][fix,0]+.6*(avg[fix]-.5)/.2820947918;D['sh'][fix,1:]*=.4
D={k:v[~reject] for k,v in D.items()};np.savez_compressed(a.out/'candidate.npz',**D,step=f['step']);export_ply(a.out/'candidate.npz',a.out/'shared-longitudinal-bank-dusk.ply');rep={'raw':n,'final':len(D['means']),'rejected':int(reject.sum()),'scaleConstrained':int((shrink<.99).sum()),'colorCorrectedTrainingOnly':int(fix.sum()),'limits':'Measured seed support, source training alpha and physical covariance. Lower-bank field constrained to measured and inferred source-supported initial samples; avoids the prior shared skyline including upper longitudinal layer. No holdout positions or colors used.'};json.dump(rep,open(a.out/'report.json','w'),indent=2);print(rep)
