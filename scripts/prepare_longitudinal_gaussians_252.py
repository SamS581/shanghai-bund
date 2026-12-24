"""Train a separate world-anchored urban horizon, using newly measured
north/south stereo; no overlap with existing far and route-local volumes."""
import json,struct,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
from photoreal_ply import import_ply,export_ply
from reconstruct_longitudinal_stereo_252 import basis,project
cv2.setNumThreads(1)
out=Path('longitudinal-native-252');out.mkdir(exist_ok=True);ds=out/'train';(ds/'images').mkdir(parents=True,exist_ok=True);(ds/'sparse/0').mkdir(parents=True,exist_ok=True)
poses=json.load(open('capture/poses.json'))['poses'];train=[p for p in poses if p['role']=='train'];O=np.array([58.79286488137843,2.0385003113340723,226.02270036709996]);prior=out/'old-far.npz';import_ply('shared-far-v4-constrained.ply',prior);old=np.load(prior);tree=cKDTree(old['means']);seeds=[];colors=[];allreport={};groups={}
for label,heading,dir in [('north',0,-1),('south',180,1)]:
 q=np.load('longitudinal-'+label+'-252/points.npz');P=q['xyz'];rgb=q['color'];cam=q['camera'];sup=q['support']
 ok=((P[:,2]<-235) if dir<0 else (P[:,2]>325))&(P[:,1]>2)&(P[:,1]<260)&(sup>=1)
 P=P[ok];rgb=rgb[ok];cam=cam[ok];sup=sup[ok]
 # Remove overlapping skyline and near route geometry. Fuse into 1m voxels then
 # retain repeated stereo evidence or a sample with two independent depth checks.
 v=np.floor(P/1.15).astype(int);key,inv=np.unique(v,axis=0,return_inverse=True);n=len(key);count=np.bincount(inv);nd=np.bincount(np.unique(np.column_stack([inv,cam]),axis=0)[:,0],minlength=n)
 mean=np.stack([np.bincount(inv,weights=P[:,i])/count for i in range(3)],axis=1);col=np.stack([np.bincount(inv,weights=rgb[:,i]/255)/count for i in range(3)],axis=1);support=np.zeros(n,np.int16);np.maximum.at(support,inv,sup)
 d=tree.query(mean-O,workers=3)[0];keep=((nd>=2)|(support>=2))&(d>3.5)
 mean=mean[keep];col=col[keep];groups[heading]=mean;seeds.append(mean);colors.append(col)
 allreport[label]={'rawCrossSupported':int(ok.sum()),'uniqueVoxels':n,'seedCount':len(mean),'excludedExistingFarOrLowSupport':int((~keep).sum())}
P=np.concatenate(seeds);col=np.concatenate(colors);n=len(P);assert n>6000
# A one-metre voxel is a physical sample, not an arbitrary enlarged billboard.
tree2=cKDTree(P);dist=tree2.query(P,k=4,workers=3)[0][:,1:];scale=np.clip(np.median(dist,axis=1)*.70,.42,2.3);sh=np.zeros((n,9,3),np.float32);sh[:,0]=(col-.5)/.2820947918;quat=np.zeros((n,4),np.float32);quat[:,0]=1
np.savez_compressed(out/'initial.npz',means=(P-O).astype(np.float32),scales=np.log(scale[:,None]*np.ones((n,3))).astype(np.float32),quats=quat,opacities=np.full(n,-.65,np.float32),sh=sh,step=np.array(0))
export_ply(out/'initial.npz',ds/'init.ply')
W,H,F=1536,1024,1300.;X,Y=np.meshgrid((np.arange(W,dtype=np.float32)+.5-W/2)/F,(np.arange(H,dtype=np.float32)+.5-H/2)/F);rows=[]
# Every fifth-ish training panorama, interleaved across the path. Frozen holdout
# all 28 are never touched by this script.
ids=np.rint(np.linspace(0,len(train)-1,28)).astype(int)
for heading,B in groups.items():
 M,_=basis(heading);RAYS=M[2]+X[...,None]*M[0]+Y[...,None]*M[1]
 for i in ids:
  p=train[i];C=np.array(p['cameraLocalM']);Q=np.array(p['rotationCameraToWorld'],np.float32);pc=(B-C)@M.T;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*F+W/2-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.1)*F+H/2-.5).astype(int);good=(z>55)&(u>=0)&(u<W)&(v>=0)&(v<H)
  if good.sum()<250:continue
  depth=np.full((H,W),np.inf,np.float32);np.minimum.at(depth,(v[good],u[good]),z[good]);valid=np.isfinite(depth);nearest=distance_transform_edt(~valid,return_indices=True);dep=depth[tuple(nearest[1])];support=nearest[0]<10
  lab=np.asarray(Image.open(Path('capture/train')/(p['id']+'-labels.png')));a,b=project(RAYS@Q,*lab.shape[1::-1]);labels=cv2.remap(lab,a,b,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
  mask=support&(labels==2)&(RAYS[...,1]>-.018)
  # Independently measured nearer geometry occludes a prospective far point.
  d=np.load(Path('capture/depth')/(p['id']+'.npz'));dh,dw=d['shape'];ix=d['index'];depths=d['depth'];az=(ix%dw+.5)/dw*2*np.pi;el=(.5-(ix//dw+.5)/dh)*np.pi;ray=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],axis=-1)@Q.T;loc=(ray*depths[:,None])@M.T;zz=loc[:,2];uu=np.rint(loc[:,0]/np.maximum(zz,.1)*F+W/2-.5).astype(int);vv=np.rint(loc[:,1]/np.maximum(zz,.1)*F+H/2-.5).astype(int);g=(zz>3)&(uu>=0)&(uu<W)&(vv>=0)&(vv<H)&(d['agree']>=2)
  near=np.full((H,W),1e5,np.float32);np.minimum.at(near,(vv[g],uu[g]),zz[g]);near=cv2.erode(near,np.ones((13,13),np.uint8));mask&=~((near<dep*.73)&(near<280))
  mask=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0
  if mask.sum()<2500:continue
  im=np.asarray(Image.open(Path('full-originals')/(p['id']+'.jpg')).convert('RGB'));px,py=project(RAYS@Q,*im.shape[1::-1]);rgb=cv2.remap(im,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  rgba=np.dstack([np.where(mask[...,None],rgb,0),np.uint8(mask)*255]);name=f"{p['id']}-{heading}.png";Image.fromarray(rgba).save(ds/'images'/name,compress_level=2)
  quat=Rotation.from_matrix(M).as_quat()[[3,0,1,2]];rows.append({'name':name,'photoId':p['id'],'role':'train','heading':heading,'quatWXYZ':quat.tolist(),'translation':(-M@(C-O)).tolist(),'cameraWorldM':C.tolist(),'size':[W,H],'opaquePixels':int(mask.sum())});print('prepared',name,int(mask.sum()),flush=True)
with (ds/'sparse/0/cameras.bin').open('wb') as f:f.write(struct.pack('<QiiQQ4d',1,1,1,W,H,F,F,W/2-.5,H/2-.5))
with (ds/'sparse/0/images.bin').open('wb') as f:
 f.write(struct.pack('<Q',len(rows)))
 for i,r in enumerate(rows):f.write(struct.pack('<i7di',i+1,*r['quatWXYZ'],*r['translation'],1));f.write(r['name'].encode()+b'\0');f.write(struct.pack('<Q',0))
rep={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; only frozen 144 train positions eligible','worldOriginM':O.tolist(),'size':[W,H],'intrinsics':[F,F,W/2-.5,H/2-.5],'views':rows,'initialGaussians':n,'directions':allreport,'trainingViews':len(rows),'limits':'Out-of-route only, no duplicate prior far geometry; conservative training masks exclude unknown and nearer measured occlusion. Holdout photos untouched.'};json.dump(rep,open(out/'manifest.json','w'),indent=2);print({k:v for k,v in rep.items() if k!='views'},flush=True)
