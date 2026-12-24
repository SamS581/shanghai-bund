"""Candidate daytime surface using actual independent plane fit and source photos.
No cross-time alignment or selection implied. Train-only photographic median,
strict observed coverage mask, hold-out projection assessed separately."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('plane',type=Path);p.add_argument('scene',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True);cv2.setNumThreads(2)
m=json.load(open(a.dataset/'manifest.json'));rows=[v for v in m['views'] if v['provenance']=='public'];k=json.load(open(a.plane))['planeYXZ'];step=.04;bounds=[12,82,48,126];xs=np.arange(bounds[0]+step/2,bounds[2],step);zs=np.arange(bounds[1]+step/2,bounds[3],step);x,z=np.meshgrid(xs,zs);P=np.stack([x,x*k[0]+z*k[1]+k[2],z],-1).astype('f4');colors=[];valids=[]
def source(r):
 img=np.asarray(Image.open(a.dataset/r['role']/'images'/r['name']).convert('RGB'));h,w=img.shape[:2];C=np.asarray(r['cameraWorldM']);R=Rotation.from_quat(np.array(r['quatWXYZ'])[[1,2,3,0]]).as_matrix();K=np.array(r['K']);v=(P-C)@R.T;d=v[...,2];u=(v[...,0]/np.maximum(d,.001)*K[0,0]+K[0,2]).astype('f4');vv=(v[...,1]/np.maximum(d,.001)*K[1,1]+K[1,2]).astype('f4');rgb=cv2.remap(img,u,vv,cv2.INTER_LINEAR);valid=(d>.6)&(d<25)&(u>w*.06)&(u<w*.94)&(vv>h*.61)&(vv<h*.96);# reject colorful clothing and strongly dark pixels, retaining stone dark bands
 chroma=rgb.max(2).astype(float)-rgb.min(2);valid&=(chroma<40)&(rgb.mean(2)>35)&(rgb.mean(2)<235)
 return rgb,valid
for r in rows:
 if r['role']!='train':continue
 rgb,v=source(r);colors.append(rgb);valids.append(v);print(r['photoId'],int(v.sum()),flush=True)
C=np.stack(colors).astype(np.float32);V=np.stack(valids);C[~V]=np.nan
import warnings
with warnings.catch_warnings():
 warnings.filterwarnings('ignore',category=RuntimeWarning)
 med=np.nanmedian(C,0);err=np.nanmedian(np.abs(C-med).mean(3),0)
votes=V.sum(0);good=(votes>=3)&(err<9);med=np.nan_to_num(med);im=np.dstack([np.uint8(np.clip(med,0,255)),np.uint8(good)*255]);Image.fromarray(im).save(a.out/'plaza-day-observed.png')
# Freeze actual observed pixels only; no inferred fill.
scores=[]
for r in rows:
 if r['role']!='holdout':continue
 rgb,v=source(r);ok=good&v
 if not ok.any():continue
 holdErr=np.mean(abs(rgb.astype(float)-med),axis=2);scores.append({'id':r['photoId'],'overlapCells':int(ok.sum()),'medianRGBError':float(np.median(holdErr[ok])/255),'meanRGBError':float(np.mean(holdErr[ok])/255)})
# existing actual ground atlas sampled on same unaligned grid for visual diagnostic.
s=json.load(open(a.scene/'scene-manifest.json'));prior=np.zeros_like(im)
for t in s['pavement']['tiles']:
 b=t['boundsXZ'];sel=(x>=b[0])&(x<b[2])&(z>=b[1])&(z<b[3]);
 if not sel.any():continue
 a0=np.asarray(Image.open(a.scene/t['file']).convert('RGBA'));u=((x-b[0])/(b[2]-b[0])*a0.shape[1]-.5).astype('f4');vv=((z-b[1])/(b[3]-b[1])*a0.shape[0]-.5).astype('f4');q=cv2.remap(a0,u,vv,cv2.INTER_LINEAR);prior[sel]=q[sel]
Image.fromarray(prior).save(a.out/'dusk-atlas-unaligned.png')
d0=np.where(prior[:,:,3:]>0,prior[:,:,:3],35);d1=np.where(im[:,:,3:]>0,im[:,:,:3],35);c=Image.fromarray(np.hstack([d0,d1]));c.thumbnail((1400,1000));c.save(a.out/'comparison.jpg',quality=92)
report={'boundsXZ':bounds,'texelM':step,'trainingPhotos':len(C),'observedCells':int(good.sum()),'observedM2':float(good.sum()*step**2),'medianTrainingRGBDisagreement':float(np.median(err[good])/255),'heldout':scores,'limits':'Native same-date day plane rectification. Multi-view color agreement may retain persistent occluders. Absolute world registration and scale not yet validated. No inferred fill.'};json.dump(report,open(a.out/'report.json','w'),indent=2);print(report,flush=True)
