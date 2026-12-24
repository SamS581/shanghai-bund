"""Regularize missing lower facade and bank surfaces beneath actual stereo
columns. New vertical depths are inferred, not measured; source color must
agree across training panoramas. Reject sky, person and vehicle evidence."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
from photoreal_ply import export_ply
cv2.setNumThreads(1)
root=Path('longitudinal-native-252');out=Path('longitudinal-base-259');out.mkdir(exist_ok=True);O=np.array(json.load(open(root/'manifest.json'))['worldOriginM']);old=np.load(root/'constrained/candidate.npz');oldP=old['means']+O;prior=np.load(root/'old-far.npz')['means']+O
seeds=[];stats={}
for name,sign in [('north',-1),('south',1)]:
 p=np.load('longitudinal-'+name+'-252/points.npz');P=p['xyz'];cam=p['camera'];sup=p['support'];keep=((P[:,2]<-235) if sign<0 else (P[:,2]>325))&(P[:,1]>1.5)&(sup>=1);P=P[keep];cam=cam[keep];sup=sup[keep]
 # Independent cameras supporting physical xz columns, regularization at
 # distant-building scale rather than filling the full scene bounding box.
 grid=np.floor(P[:,[0,2]]/3.).astype(np.int32);g,iv=np.unique(grid,axis=0,return_inverse=True);n=len(g);count=np.bincount(iv);distinct=np.bincount(np.unique(np.c_[iv,cam],axis=0)[:,0],minlength=n);minY=np.full(n,np.inf);maxY=np.full(n,-np.inf);np.minimum.at(minY,iv,P[:,1]);np.maximum.at(maxY,iv,P[:,1]);xy=np.column_stack([np.bincount(iv,weights=P[:,i])/count for i in [0,2]]);cc=(count>=5)&(distinct>=2)&(maxY-minY>5)&(maxY>7)
 # Extension is bounded by observed lowest elevation and a physically
 # plausible coastal ground level. Every candidate must later agree in images.
 points=[]
 for i in np.flatnonzero(cc):
  start=max(-4.3,minY[i]-max(22.,min(55.,.5*(maxY[i]+minY[i]))));stop=min(maxY[i],minY[i]+8.)
  for y in np.arange(start,stop,2.2):points.append([xy[i,0],y,xy[i,1]])
 points=np.asarray(points,np.float32);seeds.append(points);stats[name]={'rawMeasuredColumns':int(cc.sum()),'proposedPoints':len(points)}
P=np.concatenate(seeds);d=cKDTree(oldP).query(P,workers=3)[0];d0=cKDTree(prior).query(P,workers=3)[0];P=P[(d>1.5)&(d0>2.5)];n=len(P);assert n>1000;Nviews=24
views=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];ixview=np.rint(np.linspace(0,len(views)-1,Nviews)).astype(int)
vis=np.zeros(n,np.int16);hit=vis.copy();color=np.zeros((n,3),np.float32);sq=color.copy();lowHit=vis.copy();oldCombined=np.concatenate([oldP,prior])
def project(P,C,Q,W,H):
 a=(P-C)@Q;d=np.linalg.norm(a,axis=1);a/=np.maximum(d[:,None],.001);u=(np.arctan2(a[:,0],-a[:,2])%(2*np.pi))*W/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(a[:,1],-1,1))/np.pi)*H-.5;return u,v,d
for i in ixview:
 q=views[i];C=np.array(q['cameraLocalM']);Q=np.asarray(q['rotationCameraToWorld'],np.float32);lab=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));H,W=lab.shape;u,v,depth=project(P,C,Q,W,H);uu=np.rint(u).astype(int)%W;vv=np.clip(np.rint(v).astype(int),0,H-1)
 # Occlusion from known static prior and candidate column front surfaces;
 # tolerance allows noisy depth without assigning foreground pixels to deep towers.
 d0=np.full((H,W),1e6,np.float32);uo,vo,dep=project(oldCombined,C,Q,W,H);np.minimum.at(d0,(np.clip(np.rint(vo).astype(int),0,H-1),np.rint(uo).astype(int)%W),dep);np.minimum.at(d0,(vv,uu),depth);d0=cv2.erode(d0,np.ones((3,3),np.uint8))
 active=(depth>60)&(depth<1800)&(d0[vv,uu]>depth*.84);vis+=active
 l=lab[vv,uu];terrain=np.isin(l,[0,1,3,4,8,9])&(P[:,1]<9);ok=active&((l==2)|terrain);hit+=ok;lowHit+=ok&terrain
 img=np.asarray(Image.open(Path('capture/train')/(q['id']+'-rgb.webp')).convert('RGB'),np.float32)/255;h,w=img.shape[:2];x=np.rint((u+.5)/W*w-.5).astype(int)%w;y=np.clip(np.rint((v+.5)/H*h-.5).astype(int),0,h-1);rgb=img[y,x];color[ok]+=rgb[ok];sq[ok]+=rgb[ok]**2
avg=color/np.maximum(hit,1)[:,None];std=np.sqrt(np.maximum(sq/np.maximum(hit,1)[:,None]-avg*avg,0).mean(-1));ratio=hit/np.maximum(vis,1)
valid=(hit>=3)&(ratio>=.48)&(std<.20)
# Require building material unless geometry is a low, bank-level connection.
valid&=((lowHit<hit*.65)|(P[:,1]<7))
# Actual inferred points support source colors but are not a survey.
P=P[valid];avg=avg[valid];hits=hit[valid];nn=len(P);sh=np.zeros((nn,9,3),np.float32);sh[:,0]=(avg-.5)/.2820947918;quat=np.zeros((nn,4),np.float32);quat[:,0]=1
sc=np.log(np.tile([1.40,1.55,1.40],(nn,1))).astype(np.float32);op=np.clip(-.7+.10*(hits-3),-.7,.6).astype(np.float32);D={'means':(P-O).astype(np.float32),'scales':sc,'quats':quat,'opacities':op,'sh':sh}
np.savez_compressed(out/'base.npz',**D,step=np.array(0));export_ply(out/'base.npz',out/'shared-longitudinal-base-dusk.ply')
rep={'columns':stats,'eligibleAfterProximity':n,'acceptedInferredPoints':nn,'trainingViews':len(ixview),'medianTrainingSupport':float(np.median(hits)) if nn else 0,'minElevationM':float(P[:,1].min()) if nn else None,'limits':'Measured xz columns extended downward/infilled; their vertical completion is inferred, only retained where 3+ actual training view semantic color samples agree. Whole-photo holdouts untouched, no sky/dynamic people/vehicles copied.'};json.dump(rep,open(out/'report.json','w'),indent=2);print(rep)
