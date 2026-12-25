"""Freeze two independent whole-panorama views of fitted western crown.
Actual source references are private, not used for geometry or texture."""
from pathlib import Path
from PIL import Image
import json,numpy as np,cv2
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'bund-center-875-actual';d.mkdir(exist_ok=True);r=json.load(open(p/'bund-center-871/fit-872-public.json'));cx,cz=r['centerXZ'];X=np.array([cx,147.,cz]);pose=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];W=H=640;fov=43.;f=.5*W/np.tan(np.deg2rad(fov/2));yy,xx=np.mgrid[:H,:W];rays=np.stack([(xx+.5-W/2)/f,(yy+.5-H/2)/f,np.ones_like(xx)],-1);rays/=np.linalg.norm(rays,axis=-1,keepdims=True);rows=[]
for z in [194,265]:
 q=min(pose,key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);fw=X-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);a=rays@R@np.array(q['rotationCameraToWorld']);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
 src=Path('native-route-holdout')/(q['id']+'.jpg')
 if not src.exists():src=Path('capture/holdout')/(q['id']+'-rgb.webp')
 im=np.asarray(Image.open(src).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);Image.fromarray(rgb).save(d/f'reference-{z}-private.png')
 rows.append({'station':z,'sourceId':q['id'],'role':'holdout','C':C.tolist(),'R':R.tolist(),'size':W,'fov':fov})
(d/'cases-private.json').write_text(json.dumps(rows,indent=2));print(rows)
