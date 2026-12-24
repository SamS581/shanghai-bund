"""Native daytime field: constrain to actual training silhouette and known
geometry, preserving legacy areas outside training support. Private owner
source masks remain local. No withhold colors or positions used by filter."""
import argparse,json,cv2,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image
from photoreal_ply import import_ply,export_ply
cv2.setNumThreads(1)
p=argparse.ArgumentParser();p.add_argument('raw',type=Path);a=p.parse_args();root=Path('day-native-248');out=root/'pruned';out.mkdir(exist_ok=True);m=json.load(open(root/'manifest.json'));O=np.asarray(m['worldOriginM']);import_ply(a.raw,out/'raw.npz');f=np.load(out/'raw.npz');prior=np.load(root/'old-day.npz');init=np.load(root/'warm-initial.npz');keys=['means','scales','quats','opacities','sh']
D={k:f[k].copy() for k in keys};P=D['means'];n=len(P);sc=np.exp(D['scales']);Q=D['quats']/np.maximum(np.linalg.norm(D['quats'],axis=1,keepdims=True),1e-8);rot=Rotation.from_quat(Q[:,[1,2,3,0]]).as_matrix().astype(np.float32);cov=(rot*sc[:,None,:])@((rot*sc[:,None,:]).transpose(0,2,1));rgb=np.clip(.5+D['sh'][:,0]*.2820947918,0,1);dark=rgb.mean(1)<.13
vis=np.zeros(n,np.uint16);hit=vis.copy();foot=np.zeros(n,np.float32);maxSigma=np.zeros(n,np.float32);color=np.zeros((n,3),np.float32);colorHits=vis.copy()
# Keep owner and public role separate in report; no private per-view positions emitted.
for q in [r for r in m['views'] if r['role']=='train']:
 Nw,Nh=q['size'];K=np.asarray(q['K']);R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix().astype(np.float32);t=np.asarray(q['translation'],np.float32);pc=P@R.T+t;z=pc[:,2];fx,fy=K[0,0],K[1,1];u=np.int32(pc[:,0]/np.maximum(z,.1)*fx+K[0,2]+.5);v=np.int32(pc[:,1]/np.maximum(z,.1)*fy+K[1,2]+.5);ix=np.flatnonzero((z>100)&(u>=0)&(u<Nw)&(v>=0)&(v<Nh));mask=np.asarray(Image.open(root/'train/masks'/(Path(q['name']).stem+'.png')).convert('L'))>128
 dil=cv2.dilate(np.uint8(mask),np.ones((9,9),np.uint8))>0;yes=dil[v[ix],u[ix]];vis[ix]+=1;hit[ix]+=yes
 X,Y,Z=pc[ix].T;J=np.zeros((len(ix),2,3),np.float32);J[:,0,0]=fx/Z;J[:,0,2]=-fx*X/Z**2;J[:,1,1]=fy/Z;J[:,1,2]=-fy*Y/Z**2;J=J@R;A=J@cov[ix]@J.transpose(0,2,1);val,axes=np.linalg.eigh(A);ss=np.sqrt(np.maximum(val,1e-4));maxSigma[ix]=np.maximum(maxSigma[ix],ss[:,1]);off=axes*ss[:,None,:]*1.5;acc=yes.astype(np.float32)
 for j in range(2):
  for sign in [-1,1]:
   uu=np.int32(u[ix]+sign*off[:,0,j]);vv=np.int32(v[ix]+sign*off[:,1,j]);ok=(uu>=0)&(uu<Nw)&(vv>=0)&(vv<Nh);acc[ok]+=dil[vv[ok],uu[ok]]
 foot[ix]+=acc/5;strict=mask[v[ix],u[ix]];ii=ix[strict];im=np.asarray(Image.open(root/'train/images'/q['name']).convert('RGB'),np.float32)/255;color[ii]+=im[v[ii],u[ii]];colorHits[ii]+=1
ratio=hit/np.maximum(vis,1);foot/=np.maximum(vis,1);dprior=cKDTree(prior['means']).query(P,workers=3)[0];dinit=cKDTree(init['means']).query(P,workers=3)[0];op=1/(1+np.exp(-D['opacities']))
# Preserve prior-proximate points when source views do not cover route sectors;
# reject unsupported new floaters, overly broad dark silhouettes, implausible
# locations. Appearance is neither arbitrary recolor nor separate flat backdrop.
reject=(dinit>28)|(op<.012)|((vis>=4)&(ratio<.22)&(dprior>3))|((maxSigma>4)&dark&(vis>=4)&(foot<.58)&(dprior>1.2))
shrink=np.ones(n,np.float32);k=(maxSigma>6)&(foot<.75)&(vis>=4);shrink[k]=np.minimum(1,5.0/np.maximum(maxSigma[k],1e-3));D['scales']+=np.log(np.maximum(.25,shrink))[:,None]
# Remove trained dark artifacts when repeatedly visible source material is
# brighter, only small constrained subset. Use actual training consensus.
avg=color/np.maximum(colorHits,1)[:,None];recolor=dark&(colorHits>=5)&(avg.mean(1)-rgb.mean(1)>.34)&~reject;D['sh'][recolor,0]=(avg[recolor]-.5)/.2820947918;D['sh'][recolor,1:]*=.4
keep=~reject;new={k:v[keep] for k,v in D.items()}
legacy=prior['means'];oldgap=cKDTree(new['means']).query(legacy,workers=3)[0];retain=oldgap>np.maximum(2.0,np.exp(prior['scales']).max(1)*1.5)
new={k:np.concatenate([v,prior[k][retain]]) for k,v in new.items()};np.savez_compressed(out/'candidate.npz',**new,step=np.array(0));export_ply(out/'candidate.npz',out/'shared-far-day-native.ply')
r={'rawGaussians':n,'rejected':int(reject.sum()),'covarianceShrunk':int((shrink<.99).sum()),'recoloredTrainingOnly':int(recolor.sum()),'retainedUncoveredLegacy':int(retain.sum()),'finalPoints':len(new['means']),'trainCount':sum(q['role']=='train' for q in m['views']),'limits':'Training-only mask and geometry proximity. Existing actual day field retained outside candidate support; owner pixels private.'};json.dump(r,open(out/'report.json','w'),indent=2);print(r)
