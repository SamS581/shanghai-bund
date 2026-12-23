"""Reproject actual 2015 licensed sky observations into an equirectangular
background; uncovered directions retain CC0 Poly Haven overcast sky. Real
photo colors are normalized to blend; not a measured HDR environment.
"""
import argparse,json,hashlib
from pathlib import Path
import cv2,numpy as np,pycolmap as c
p=argparse.ArgumentParser();p.add_argument('sfm',type=Path);p.add_argument('originals',type=Path);p.add_argument('cal',type=Path);p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
cv2.setNumThreads(2)
r=c.Reconstruction(str(a.sfm/'sparse/0'));ims={int(im.name[:3]):im for im in r.images.values()};cal=json.load(open(a.cal));A=np.array(cal['A']);W,H=2048,1024
theta=((np.arange(W)+.5)/W-.5)*2*np.pi;phi=(.5-(np.arange(H)+.5)/H)*np.pi
t,p=np.meshgrid(theta,phi);dirs=np.stack([np.cos(p)*np.cos(t),np.sin(p),np.cos(p)*np.sin(t)],-1)
base=cv2.resize(cv2.imread(str(a.base)),(W,H),interpolation=cv2.INTER_CUBIC).astype('float32')
masks={
 0:[(0,0),(1100,0),(1100,215),(740,200),(500,220),(350,180),(300,220),(0,225)],
 1:[(0,0),(1100,0),(1100,320),(950,260),(820,245),(680,300),(520,310),(390,320),(0,330)],
 5:[(0,0),(1100,0),(1100,180),(850,235),(650,215),(420,190),(320,86),(240,86),(180,250),(0,265)],
 6:[(0,0),(1100,0),(1100,243),(960,175),(900,100),(840,180),(650,330),(480,340),(300,315),(180,375),(0,375)],
 7:[(0,0),(1100,0),(1100,280),(820,240),(730,100),(670,25),(620,100),(525,265),(390,310),(200,330),(0,370)],
 9:[(0,0),(1100,0),(1100,38),(830,30),(740,118),(650,255),(500,275),(0,270)],
 10:[(0,0),(1100,0),(1100,102),(700,120),(475,95),(350,71),(210,110),(135,220),(0,250)],
 11:[(0,0),(1100,0),(1100,45),(910,40),(730,60),(675,104),(575,220),(360,260),(0,260)],
 13:[(0,0),(1100,0),(1100,123),(965,143),(880,115),(790,180),(650,238),(480,260),(420,250),(360,315),(0,330)]
}
rgb=np.zeros((H,W,3),'float32');den=np.zeros((H,W),'float32');coverage=np.zeros((H,W),'float32');sources=[]
for i,ring in masks.items():
 im=ims.get(i);file=a.originals/f'{i:03}.jpg'
 if not file.exists():continue
 src=cv2.resize(cv2.imread(str(file)),(1280,960),interpolation=cv2.INTER_AREA);h,w=src.shape[:2];mask=np.zeros((h,w),'uint8')
 cv2.fillPoly(mask,[np.rint(np.array(ring)*[w/1100,h/825]).astype('int32')],255)
 feather=cv2.distanceTransform(mask,cv2.DIST_L2,3)
 if im:
  R=im.cam_from_world().rotation.matrix()@A.T;f,cx,cy,k=im.camera.params;f*=w/im.camera.width;cx*=w/im.camera.width;cy*=w/im.camera.width
 else:
  # North-looking unmatched photograph: approximate horizon orientation,
  # excluded from measured camera network. Used for sky appearance only.
  direction=np.array([.02,.12,-1.]);direction/=np.linalg.norm(direction);right=np.cross(direction,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(direction,right);R=np.stack([right,down,direction]);f,cx,cy,k=w*.915,w/2,h/2,.11
 rays=dirs@R.T;uv=rays[...,:2]/np.maximum(rays[...,2,None],.00001);uv*=1+k*np.sum(uv*uv,axis=-1,keepdims=True);uv=(uv*f+[cx,cy]).clip(-1e5,1e5).astype('float32')
 val=cv2.remap(feather,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
 weight=np.clip(val/110,0,1)*np.clip(rays[...,2],0,1)**2*(p>0)
 photo=cv2.remap(src,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype('float32')
 ok=weight>.35
 if ok.sum()<100:continue
 # Preserve cloud variation but align exposure/white balance toward the
 # existing sky for smooth transitions at unobserved directions.
 srcMid=np.median(photo[ok],0);baseMid=np.median(base[ok],0)
 adjusted=np.clip(photo-srcMid+baseMid+6,0,255)
 rgb+=adjusted*weight[...,None];den+=weight;coverage=np.maximum(coverage,weight.astype('float32'))
 sources.append({'sourceIndex':i,'pixelsWithStrongSupport':int(ok.sum()),'registered':im is not None})
 blend=np.minimum(.92,coverage*1.25)
out=np.uint8(np.clip(base*(1-blend[...,None])+rgb/np.maximum(den[...,None],.000001)*blend[...,None],0,255))
cv2.imwrite(str(a.out),out,[cv2.IMWRITE_WEBP_QUALITY,90])
print(json.dumps({'sourceViews':sources,'supportedSkyFraction':float((coverage[:H//2]>.2).mean()),'sha256':hashlib.sha256(a.out.read_bytes()).hexdigest(),'license':'CC BY-SA 4.0; Soramimi 2015 + Poly Haven CC0; exposure-normalized photographed sky, moderate blend with fallback, one approximate orientation'},indent=2))
