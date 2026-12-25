"""Freeze independent 229m wide plaza crop; 194m uses earlier 861
whole-photo holdout with identical camera. Source only, no fitting."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'south-plaza-trees-882-actual';d.mkdir(exist_ok=True)
r=json.load(open(p/'south-plaza-installation-861-actual/case-private.json'));r['station']=194
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-229.));C=np.array(q['cameraLocalM']);X=np.array([18.,-0.6,222.]);fw=X-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);W=H=640;fov=85.;f=.5*W/np.tan(np.deg2rad(fov/2));yy,xx=np.mgrid[:H,:W];rays=np.stack([(xx+.5-W/2)/f,(yy+.5-H/2)/f,np.ones_like(xx)],-1);rays/=np.linalg.norm(rays,axis=-1,keepdims=True);a=rays@R@np.array(q['rotationCameraToWorld']);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
src=Path('native-route-holdout')/(q['id']+'.jpg')
if not src.exists():src=Path('capture/holdout')/(q['id']+'-rgb.webp')
im=np.asarray(Image.open(src).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);Image.fromarray(rgb).save(d/'reference-229-private.png')
(d/'cases-private.json').write_text(json.dumps([r,{'station':229,'C':C.tolist(),'R':R.tolist(),'fov':fov,'size':W,'role':'holdout','sourceId':q['id']}],indent=2))
