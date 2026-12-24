"""Bake real overcast pavement into the existing metric terrain coordinate system.
Train-only depth-supported observations, robust multiview color, no people.
No default promotion until independent day holdout and integrated visual checks.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('plane',type=Path);p.add_argument('align',type=Path);p.add_argument('fit',type=Path);p.add_argument('lamps',type=Path);p.add_argument('depth',type=Path);p.add_argument('scene',type=Path);p.add_argument('out',type=Path);p.add_argument('--blended',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True);cv2.setNumThreads(2)
m=json.load(open(a.dataset/'manifest.json'));k=np.array(json.load(open(a.plane))['planeYXZ']);j=json.load(open(a.align));la=json.load(open(a.lamps));k2=np.array(la['targetPlane']);s,deg,dx,dz,dy=json.load(open(a.fit))['fitParameters'];anchor=np.array(j['anchorM']);ns=np.array([-k[0],1,-k[1]]);ns/=np.linalg.norm(ns);nt=np.array([-k2[0],1,-k2[1]]);nt/=np.linalg.norm(nt);cr=np.cross(ns,nt);Q=Rotation.from_rotvec(cr/max(np.linalg.norm(cr),1e-9)*np.arctan2(np.linalg.norm(cr),np.dot(ns,nt))).as_matrix();Q=Rotation.from_rotvec(-np.deg2rad(deg)*nt).as_matrix()@Q;A=np.array([anchor[0],anchor@k[:2]+k[2],anchor[1]]);B2=anchor+np.array([dx,dz]);B=np.array([B2[0],B2@k2[:2]+k2[2]+dy,B2[1]])
rows=[v for v in m['views'] if v['provenance']=='public'];train=[v for v in rows if v['role']=='train'];hold=[v for v in rows if v['role']=='holdout'];assert not {v['photoId'] for v in train}&{v['photoId'] for v in hold}
smeta=json.load(open(a.scene/'scene-manifest.json'));g=smeta['pavement'];ct=smeta['coherentPavement'];tint=np.array(smeta['lightingVariants']['day']['groundTint'],np.float32)
# Limit patch to region actually captured by the near-field depth network.
bounds=[19.,100.,34.,132.];step=.04;x,z=np.meshgrid(np.arange(bounds[0]+step*.5,bounds[2],step),np.arange(bounds[1]+step*.5,bounds[3],step));P=np.stack([x,x*k2[0]+z*k2[1]+k2[2]+dy,z],-1).astype('f4');lamps=np.unique(np.asarray([p['world'] for v in la['views'] for p in v['projections']]),axis=0);lamps=lamps[lamps[:,2].argsort()];rail=np.interp(z,lamps[:,2],lamps[:,0]);inside=x<rail-.75
base=np.zeros(x.shape+(4,),np.uint8)
for t in ct['tiles']:
 b=t['boundsXZ'];sel=(x>=b[0])&(x<b[2])&(z>=b[1])&(z<b[3])
 if not sel.any():continue
 im=np.asarray(Image.open(a.scene/t['file']).convert('RGBA'));uu=((x-b[0])/(b[2]-b[0])*im.shape[1]-.5).astype('f4');vv=((z-b[1])/(b[3]-b[1])*im.shape[0]-.5).astype('f4');r=cv2.remap(im,uu,vv,cv2.INTER_LINEAR);base[sel]=r[sel]
def camera(v):
 C=(np.array(v['cameraWorldM'])-A)@Q.T*s+B;R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix()@Q.T;K=np.array(v['K']);return C,R,K
def sample(v,training):
 C,R,K=camera(v);im=np.asarray(Image.open(a.dataset/v['role']/'images'/v['name']).convert('RGB'));h,w=im.shape[:2];pc=(P-C)@R.T;dep=pc[...,2];u=(pc[...,0]/np.maximum(dep,.001)*K[0,0]+K[0,2]).astype('f4');vv=(pc[...,1]/np.maximum(dep,.001)*K[1,1]+K[1,2]).astype('f4');rgb=cv2.remap(im,u,vv,cv2.INTER_LINEAR);chroma=rgb.max(2).astype('f4')-rgb.min(2);valid=inside&(dep>.6)&(dep<24)&(u>15)&(u<w-15)&(vv>h*.58)&(vv<h*.96)&(chroma<36)&(rgb.mean(2)>42)&(rgb.mean(2)<235)
 support=np.zeros(valid.shape,bool)
 if training:
  a0=np.load(a.depth/(v['photoId']+'-depth.npz'));d=a0['depth'];ok=a0['valid'];ground=a0['ground'];dh,dw=d.shape;px=(u*dw/w+(dw/w-1)*.5).astype('f4');py=(vv*dh/h+(dh/h-1)*.5).astype('f4')
  near=cv2.remap(d,px,py,cv2.INTER_NEAREST);o=cv2.remap(ok.astype('u1'),px,py,cv2.INTER_NEAREST)>0;gm=cv2.dilate(np.uint8(ground),np.ones((7,7),np.uint8))>0;support=(cv2.remap(gm.astype('u1'),px,py,cv2.INTER_NEAREST)>0)&valid
  # Do not accept a texel known to be blocked by a supported nearer object.
  valid&=~(o&(near<dep-.22))
 return rgb,valid,support
colors=[];valids=[];supports=[]
for v in train:
 rgb,valid,support=sample(v,True);colors.append(rgb);valids.append(valid);supports.append(support);print(v['photoId'],int(valid.sum()),int((valid&support).sum()),flush=True)
C=np.stack(colors).astype('f4');V=np.stack(valids);S=np.stack(supports);C[~V]=np.nan
import warnings
with warnings.catch_warnings():
 warnings.filterwarnings('ignore',category=RuntimeWarning);med=np.nanmedian(C,0);err=np.nanmedian(np.abs(C-med).mean(3),0)
votes=V.sum(0);sv=(V&S).sum(0);raw=(votes>=3)&(sv>=2)&(err<9)&(base[:,:,3]>250)&inside
# Reject tiny disconnected specks, ensure explicit unknowns. Feather only
# inside accepted region, no invented full texture.
n,l,st,_=cv2.connectedComponentsWithStats(raw.astype('u1'));good=(l>0)&(st[l,cv2.CC_STAT_AREA]>=25);med=np.nan_to_num(med);rgba=np.dstack([np.uint8(np.clip(med,0,255)),np.uint8(good)*255]);Image.fromarray(rgba).save(a.out/'day-plaza-corroborated.png')
old=base[:,:,:3].astype('f4')/255*tint;new=med/255;blend=old.copy()
for t in ct['tiles']:
 bn=t['boundsXZ'];sel=(x>=bn[0])&(x<bn[2])&(z>=bn[1])&(z<bn[3]);f=a.blended/(t['tile']+'-day-actual-304.png')
 if not sel.any() or not f.exists():continue
 im=np.asarray(Image.open(f).convert('RGBA'));uu=((x-bn[0])/(bn[2]-bn[0])*im.shape[1]-.5).astype('f4');vv=((z-bn[1])/(bn[3]-bn[1])*im.shape[0]-.5).astype('f4');q=cv2.remap(im,uu,vv,cv2.INTER_LINEAR);blend[sel]=q[sel,:3]/255*tint
score=[]
for v in hold:
 rgb,valid,_=sample(v,False);mask=good&valid;target=rgb/255.
 if not mask.any():continue
 score.append({'photoId':v['photoId'],'fixedGroundTexelSamples':int(mask.sum()),'oldTintMAE':float(np.mean(abs(old[mask]-target[mask]))),'newRealMAE':float(np.mean(abs(new[mask]-target[mask]))),'blendedMAE':float(np.mean(abs(blend[mask]-target[mask])))})
# For inspection, show old tint and new real source color; don't select automatically.
o=np.uint8(np.clip(old,0,1)*255);o[base[:,:,3]==0]=40;newi=np.uint8(np.clip(new,0,1)*255);newi[~good]=40;Image.fromarray(np.hstack([o,newi])).save(a.out/'comparison.jpg',quality=91)
report={'boundsXZ':bounds,'texelM':step,'observedCells':int(good.sum()),'observedM2':float(good.sum()*step**2),'trainPhotos':len(train),'holdouts':score,'meanOldTintMAE':float(np.mean([r['oldTintMAE'] for r in score])),'meanNewRealMAE':float(np.mean([r['newRealMAE'] for r in score])),'meanBlendedMAE':float(np.mean([r['blendedMAE'] for r in score])),'limits':'All evaluated atlas texels were fixed by training support. Day 2025 static source only, low-chroma region may retain persistent clothing. Ground plane similarity still has ~27px median independent lamp error. No automatic merge; compare actual browser views and stripe alignment.'};(a.out/'report.json').write_text(json.dumps(report,indent=2));print(report)
