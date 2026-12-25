"""Frozen independent whole-photo source crop centered on fitted object,
not used for fit. Fixed source polygon for actual installation region set
before renderer output. Geometry and illumination mood comparison only."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'south-plaza-installation-861-actual';d.mkdir(exist_ok=True)
r=json.load(open(p/'south-plaza-structure-856/bowl-857-public.json'));X=np.array(r['topRingCenterWorldM']);poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-194.));C=np.array(q['cameraLocalM']);target=X.copy();target[1]=-1.3;fw=target-C;fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(fw,right);R=np.stack([right,down,fw]);W=H=640;fov=85.;f=.5*W/np.tan(np.deg2rad(fov*.5));yy,xx=np.mgrid[:H,:W];rays=np.stack([(xx+.5-W/2)/f,(yy+.5-H/2)/f,np.ones_like(xx)],-1);rays/=np.linalg.norm(rays,axis=-1,keepdims=True);a=rays@R@np.array(q['rotationCameraToWorld']);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
src=Path('native-route-holdout')/(q['id']+'.jpg')
if not src.exists():src=Path('capture/holdout')/(q['id']+'-rgb.webp')
im=np.asarray(Image.open(src).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);Image.fromarray(rgb).save(d/'holdout-reference-private.png')
# Broad predeclared projected volume using conservative bound, excludes sky;
# semantic mask excludes people/vegetation, not used to fit source colors.
corn=np.array([X+[x,y,z] for x in (-8.5,8.5) for y in (-3.2,1.8) for z in (-8.5,8.5)]);P=(corn-C)@R.T;uv=(P[:,:2]/P[:,2:])*f+W/2;mask=np.zeros((H,W),'u1');cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(uv).astype('i4')),255)
lab=np.asarray(Image.open(Path('capture/holdout')/(q['id']+'-labels.png')));l=cv2.remap(lab,(u*lab.shape[1]-.5).astype('f4'),(v*lab.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);mask[~np.isin(l,[0,1,2,3,4,5,6,7,9,14,15,16,17,18])]=0;mask=cv2.erode(mask,np.ones((3,3),'u1'));Image.fromarray(mask).save(d/'holdout-mask-private.png')
case={'C':C.tolist(),'R':R.tolist(),'fov':fov,'size':W,'role':'holdout','sourceId':q['id'],'ROIPixels':int((mask>0).sum())};(d/'case-private.json').write_text(json.dumps(case,indent=2));print(case)
