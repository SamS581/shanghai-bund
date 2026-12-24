"""Train separate lower bank field, measured horizon stereo + bounded inferred
vertical column completion. Upper learned skyline remains unchanged."""
import json,struct,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
from photoreal_ply import export_ply
from reconstruct_longitudinal_stereo_252 import basis,project
cv2.setNumThreads(1)
root=Path('longitudinal-native-252');out=Path('longitudinal-bank-native-259');ds=out/'train';(ds/'images').mkdir(parents=True,exist_ok=True);(ds/'sparse/0').mkdir(parents=True,exist_ok=True);m=json.load(open(root/'manifest.json'));O=np.asarray(m['worldOriginM']);prior=np.load(root/'constrained/candidate.npz');old=np.load(root/'old-far.npz');inferred=np.load('longitudinal-base-259/base.npz');keys=['means','scales','quats','opacities','sh'];D={k:inferred[k].copy() for k in keys};tree=cKDTree(np.concatenate([prior['means'],old['means']]));groups={};seedAdd=[];colorAdd=[];rowsRep={}
for name,heading in [('north',0),('south',180)]:
 q=np.load('longitudinal-bank-'+name+'-259/points.npz');P=q['xyz'];rgb=q['color'];cam=q['camera'];sup=q['support'];keep=(P[:,1]>-4.8)&(P[:,1]<45)&(((P[:,2]<-225) if heading==0 else (P[:,2]>315))|(P[:,0]>180));P=P[keep];rgb=rgb[keep];cam=cam[keep];sup=sup[keep]
 key,inv=np.unique(np.floor(P/1.2).astype(np.int32),axis=0,return_inverse=True);n=len(key);count=np.bincount(inv);src=np.bincount(np.unique(np.c_[inv,cam],axis=0)[:,0],minlength=n);pts=np.column_stack([np.bincount(inv,weights=P[:,i])/count for i in range(3)]);col=np.column_stack([np.bincount(inv,weights=rgb[:,i]/255)/count for i in range(3)]);s=np.zeros(n,np.uint8);np.maximum.at(s,inv,sup);d=tree.query(pts-O,workers=3)[0];ok=((src>=2)|(s>=2))&(d>1.7);pts=pts[ok];col=col[ok];seedAdd.append(pts);colorAdd.append(col);rowsRep[name]={'crossSupported':len(P),'actualSeeds':len(pts)}
P=np.concatenate(seedAdd);rgb=np.concatenate(colorAdd);N=len(P);tr=cKDTree(P-O);d=tr.query(D['means'],workers=3)[0];inferredKeep=d>1.6;D={k:v[inferredKeep] for k,v in D.items()};sh=np.zeros((N,9,3),np.float32);sh[:,0]=(rgb-.5)/.2820947918;q=np.zeros((N,4),np.float32);q[:,0]=1;data={'means':(P-O).astype(np.float32),'scales':np.full((N,3),np.log(.85),np.float32),'quats':q,'opacities':np.full(N,-.60,np.float32),'sh':sh};D={k:np.concatenate([D[k],data[k]]) for k in keys};np.savez_compressed(out/'initial.npz',**D,step=np.array(0));export_ply(out/'initial.npz',ds/'init.ply');allP=D['means']+O;np.save(out/'measured-points.npy',P)
poses={p['id']:p for p in json.load(open('capture/poses.json'))['poses']};W,H,F=1536,1024,1300.;X,Y=np.meshgrid((np.arange(W,dtype=np.float32)+.5-W/2)/F,(np.arange(H,dtype=np.float32)+.5-H/2)/F);rows=[]
for q0 in m['views']:
 p=poses[q0['photoId']];assert p['role']=='train';heading=q0['heading'];M,_=basis(heading);RAYS=M[2]+X[...,None]*M[0]+Y[...,None]*M[1];C=np.array(p['cameraLocalM']);Q=np.asarray(p['rotationCameraToWorld'],np.float32)
 pc=(allP-C)@M.T;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*F+W/2-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.1)*F+H/2-.5).astype(int);ok=(z>55)&(u>=0)&(u<W)&(v>=0)&(v<H)
 if ok.sum()<200:continue
 depth=np.full((H,W),np.inf,np.float32);np.minimum.at(depth,(v[ok],u[ok]),z[ok]);valid=np.isfinite(depth);nearest=distance_transform_edt(~valid,return_indices=True);dep=depth[tuple(nearest[1])];support=nearest[0]<10
 lab=np.asarray(Image.open(Path('capture/train')/(p['id']+'-labels.png')));u0,v0=project(RAYS@Q,*lab.shape[1::-1]);labels=cv2.remap(lab,u0,v0,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);mask=support&np.isin(labels,[0,1,2,3,4,8,9])&(RAYS[...,1]>-.05)&(RAYS[...,1]<.15)
 # Actual nearer static depth occludes lower-bank candidate.
 dd=np.load(Path('capture/depth')/(p['id']+'.npz'));dh,dw=dd['shape'];ix=dd['index'];dep0=dd['depth'];az=(ix%dw+.5)/dw*2*np.pi;el=(.5-(ix//dw+.5)/dh)*np.pi;ray=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)@Q.T;loc=(ray*dep0[:,None])@M.T;zz=loc[:,2];uu=np.rint(loc[:,0]/np.maximum(zz,.1)*F+W/2-.5).astype(int);vv=np.rint(loc[:,1]/np.maximum(zz,.1)*F+H/2-.5).astype(int);g=(zz>3)&(uu>=0)&(uu<W)&(vv>=0)&(vv<H)&(dd['agree']>=2);near=np.full((H,W),1e5,np.float32);np.minimum.at(near,(vv[g],uu[g]),zz[g]);near=cv2.erode(near,np.ones((13,13),np.uint8));mask&=~((near<dep*.72)&(near<280));mask=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0
 if mask.sum()<2000:continue
 im=np.asarray(Image.open(Path('full-originals')/(p['id']+'.jpg')).convert('RGB'));px,py=project(RAYS@Q,*im.shape[1::-1]);rgb=cv2.remap(im,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);rgba=np.dstack([np.where(mask[...,None],rgb,0),np.uint8(mask)*255]);name=q0['name'];Image.fromarray(rgba).save(ds/'images'/name,compress_level=2);q1=dict(q0);q1['opaquePixels']=int(mask.sum());rows.append(q1);print('prepared',name,q1['opaquePixels'],flush=True)
with (ds/'sparse/0/cameras.bin').open('wb') as f:f.write(struct.pack('<QiiQQ4d',1,1,1,W,H,F,F,W/2-.5,H/2-.5))
with (ds/'sparse/0/images.bin').open('wb') as f:
 f.write(struct.pack('<Q',len(rows)))
 for i,r in enumerate(rows):f.write(struct.pack('<i7di',i+1,*r['quatWXYZ'],*r['translation'],1));f.write(r['name'].encode()+b'\0');f.write(struct.pack('<Q',0))
rep={'source':m['source'],'worldOriginM':O.tolist(),'size':[W,H],'intrinsics':[F,F,W/2-.5,H/2-.5],'views':rows,'initialGaussians':len(allP),'actualBankSeeds':N,'inferredColumnSeeds':int(inferredKeep.sum()),'directions':rowsRep,'trainingViews':len(rows),'limits':'Separate lower city field; source masks include static lower-bank semantics and true depth-supported occlusion. Inferred columns explicitly not measured. Existing trained upper skyline unchanged.'};json.dump(rep,open(out/'manifest.json','w'),indent=2);print({k:v for k,v in rep.items() if k!='views'},flush=True)
