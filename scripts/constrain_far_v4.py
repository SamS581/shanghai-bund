"""Constrain native far splats by training-only silhouette footprint and source
color. Black background is not physical geometry: for broad dark splats,
require repeatedly observed dark material and compact covariance. Preserve
small, well-supported building details and use the prior field outside learned
support. No withheld color or camera is accessed."""
import argparse,json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path);a=p.parse_args();cv2.setNumThreads(1)
m=json.load(open(a.dataset/'manifest.json'));rows=[r for r in m['views'] if r['role']=='train'];assert all(r['role']=='train' for r in rows)
f=np.load(a.model);keys=['means','scales','quats','opacities','sh'];D={k:f[k].copy() for k in keys};P=D['means'];S=np.exp(D['scales']);Q=D['quats']/np.maximum(np.linalg.norm(D['quats'],axis=1,keepdims=True),1e-8);rot=Rotation.from_quat(Q[:,[1,2,3,0]]).as_matrix().astype(np.float32);cov=(rot*S[:,None,:])@((rot*S[:,None,:]).transpose(0,2,1))
n=len(P);N=m['size'];fx=N/2/np.tan(np.radians(m['fovDegrees']/2));C=np.clip(.5+D['sh'][:,0]*.2820947918,0,1);dark=C.mean(1)<.17
vis=np.zeros(n,np.uint16);hits=vis.copy();darkHits=vis.copy();foot=np.zeros(n,np.float32);col=np.zeros((n,3),np.float32);maxSigma=np.zeros(n,np.float32);limit=np.full(n,np.inf,np.float32)
for row in rows:
 q=np.array(row['quatWXYZ']);R=Rotation.from_quat(q[[1,2,3,0]]).as_matrix().astype(np.float32);T=np.array(row['translation'],np.float32);pc=P@R.T+T;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*fx+N/2-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.1)*fx+N/2-.5).astype(int);ix=np.flatnonzero((z>50)&(u>=0)&(u<N)&(v>=0)&(v<N));uu=u[ix];vv=v[ix]
 rgba=np.asarray(Image.open(a.dataset/'train/images'/row['name']).convert('RGBA'));mask=rgba[...,3]>128;safe=cv2.distanceTransform(np.uint8(mask),cv2.DIST_L2,3)
 yes=mask[vv,uu];vis[ix]+=1;hits[ix]+=yes;rgb=rgba[vv,uu,:3].astype(np.float32)/255;darkHits[ix]+=yes&(rgb.mean(-1)<.19);col[ix]+=rgb*yes[:,None]
 X,Y,Z=pc[ix].T;J=np.zeros((len(ix),2,3),np.float32);J[:,0,0]=fx/Z;J[:,0,2]=-fx*X/Z**2;J[:,1,1]=fx/Z;J[:,1,2]=-fx*Y/Z**2;J=J@R;A=J@cov[ix]@J.transpose(0,2,1);val,axes=np.linalg.eigh(A);sigma=np.sqrt(np.maximum(val[:,1],1.e-4));maxSigma[ix]=np.maximum(maxSigma[ix],sigma)
 off=axes*np.sqrt(np.maximum(val,1.e-4))[:,None,:]*2.;acc=yes.astype(np.float32)
 for j in range(2):
  for ss in [-1,1]:
   u1=np.rint(uu+ss*off[:,0,j]).astype(int);v1=np.rint(vv+ss*off[:,1,j]).astype(int);ok=(u1>=0)&(u1<N)&(v1>=0)&(v1<N);acc[ok]+=mask[v1[ok],u1[ok]]
 foot[ix]+=acc/5.;# upper bound on projected broad dark shape when near a real edge
 b=safe[vv,uu]/np.maximum(sigma,1e-3)/1.5;strong=yes&(b<1)&(sigma>3)
 limit[ix[strong]]=np.minimum(limit[ix[strong]],np.maximum(.22,b[strong]))
ratio=hits/np.maximum(vis,1);foot/=np.maximum(vis,1);darkRatio=darkHits/np.maximum(hits,1);avg=col/np.maximum(hits,1)[:,None]
# Large dark components without source darkness are background leakage, not
# the actual building. Keep genuinely dark source-supported architectural strips.
broad=maxSigma>2.5;badBlack=dark&broad&(vis>=6)&((darkRatio<.35)|(foot<.67))
outlier=(vis>=8)&(ratio<.42)&(foot<.36)
reject=badBlack|outlier;keep=~reject
# Reduce remaining huge screen footprints to a physical, local color support.
shrink=np.ones(n,np.float32);shrink[dark&broad]=np.minimum(1,3.0/np.maximum(maxSigma[dark&broad],1e-3))
shrink=np.minimum(shrink,np.where((foot<.90)&broad,np.maximum(.25,limit),1))
# For moderately dark centers with strong true color disagreement, trust
# consensus training colors rather than black-transparent loss.
recolor=(hits>=8)&(ratio>.7)&(avg.mean(1)-C.mean(1)>.33)&(darkRatio<.2)&~reject
D['sh'][recolor,0]=(avg[recolor]-.5)/.2820947918;D['sh'][recolor,1:]*=.35
D['scales']+=np.log(np.maximum(.20,shrink))[:,None]
D={k:v[keep] for k,v in D.items()};np.savez_compressed(a.out,**D,step=f['step'])
rep={'input':n,'output':int(keep.sum()),'broadDarkRejected':int(badBlack.sum()),'unsupportedRejected':int(outlier.sum()),'covarianceReduced':int(((shrink<.99)&keep).sum()),'recoloredFromTrainingConsensus':int(recolor.sum()),'trainingPanoramas':len(rows),'limits':'Training-only alpha silhouette, projected covariance, and source color constraints. Still approximate; evaluate all actual renders before using.'}
a.out.with_suffix('.json').write_text(json.dumps(rep,indent=2));print(rep)
