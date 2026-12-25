"""Predeclare complete held-out ground camera views, static labels and 3D support masks.
The heldout colors never enter training or candidate construction."""
import json,numpy as np,math,cv2
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');out=p/'intrinsic-paving-557-qa';out.mkdir(exist_ok=True);poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def ground(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];v=np.clip((z-lo)/(hi-lo),0,1);t=v*v*(3-2*v);y=y*(1-t)+(a*x+b*z+c)*t
 return y
W=512;f=W/2/math.tan(math.radians(74)/2);V,U=np.mgrid[0:W,0:W];c=np.array([math.cos(math.radians(55)),-math.sin(math.radians(55)),0.]);right=np.array([0.,0.,1.]);R=np.stack([right,np.cross(c,right),c]);ray=np.stack([(U+.5-W/2)/f,(V+.5-W/2)/f,np.ones_like(U)],-1)@R
rows=[]
for tile in ['tile-07','tile-11']:
 d=p/f'intrinsic-paving-556-{tile}';m=json.load(open(d/'report.json'));x0,z0,x1,z1=m['boundsXZ'];tex=m['texelM'];masktex=np.asarray(Image.open(d/'intrinsic-detail-filtered.png'))[:,:,3]
 selected=sorted([q for q in poses if z0-2<q['cameraLocalM'][2]<z1+2],key=lambda q:abs(q['cameraLocalM'][2]-m['station']))[:2]
 for q in selected:
  for heading,sign in [('east',1.),('west',-1.)]:
   c=np.array([sign*math.cos(math.radians(55)),-math.sin(math.radians(55)),0.]);right=np.array([0.,0.,sign]);R=np.stack([right,np.cross(c,right),c]);ray=np.stack([(U+.5-W/2)/f,(V+.5-W/2)/f,np.ones_like(U)],-1)@R
   C=np.asarray(q['cameraLocalM']);z=C[2];r=ray@np.asarray(q['rotationCameraToWorld']);n=np.linalg.norm(r,axis=-1)
   def remap(I,nearest=False):
    h,w=I.shape[:2];u=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*w/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(r[...,1]/n,-1,1))/np.pi)*h-.5
    return cv2.remap(I,u.astype('f4'),v.astype('f4'),cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
   label=f'{tile}-{z:.2f}-{heading}-holdout';I=remap(np.asarray(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB')));lab=remap(np.asarray(Image.open(Path('capture/holdout')/(q['id']+'-labels.png'))),True)
   tt=np.ones((W,W))*4
   for _ in range(5):P=C+tt[:,:,None]*ray;tt=(ground(P[:,:,0],P[:,:,2])-C[1])/np.minimum(ray[:,:,1],-1e-4)
   P=C+tt[:,:,None]*ray;u=(P[:,:,0]-x0)/tex-.5;v=(P[:,:,2]-z0)/tex-.5;sup=cv2.remap(masktex,u.astype('f4'),v.astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>100
   valid=np.isin(lab,[0,1])&(tt>0)&(tt<12)&sup;valid=cv2.erode(valid.astype('u1'),np.ones((5,5),'u1')).astype(bool);Image.fromarray(I).save(out/(label+'-reference.png'));Image.fromarray(np.uint8(valid)*255).save(out/(label+'-mask.png'))
   rows.append({'label':label,'tile':tile,'C':C.tolist(),'RworldToCamera':R.tolist(),'focalPx':f,'size':W,'maskPixels':int(valid.sum())})
(out/'cases-private.json').write_text(json.dumps(rows,indent=2));print([(q['label'],q['maskPixels']) for q in rows])
