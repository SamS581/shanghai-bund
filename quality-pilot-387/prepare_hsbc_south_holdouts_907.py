"""Freeze previously excluded whole-source photos at two distinct positions.
Fixed façade mask is selected on references before actual Blender renders."""
from pathlib import Path
import numpy as np,cv2,json
from PIL import Image
cv2.setNumThreads(1);p=Path('quality-pilot-387');d=p/'hsbc-south-flank-907-actual';d.mkdir(exist_ok=True);r=json.load(open(p/'hsbc-south-flank-903/plane-904-public.json'));C0=np.array(r['sidePlaneCenterXZ'])
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];cases=[]
for z in [247,282]:
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);X=np.array([C0[0],12.0,C0[1]]);fw=X-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);W=H=640;fov=26.;f=.5*W/np.tan(np.deg2rad(fov/2));yy,xx=np.mgrid[:H,:W];ray=np.stack([(xx+.5-W/2)/f,(yy+.5-H/2)/f,np.ones_like(xx)],-1);ray/=np.linalg.norm(ray,axis=-1,keepdims=True);a=ray@R@np.array(q['rotationCameraToWorld']);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
 src=Path('native-route-holdout')/(q['id']+'.jpg')
 if not src.exists():src=Path('capture/holdout')/(q['id']+'-rgb.webp')
 im=np.asarray(Image.open(src).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);Image.fromarray(rgb).save(d/f'reference-{z}-private.png')
 lab=np.asarray(Image.open(Path('capture/holdout')/(q['id']+'-labels.png')));l=cv2.remap(lab,(u*lab.shape[1]-.5).astype('f4'),(v*lab.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);Image.fromarray(l).save(d/f'labels-{z}-private.png')
 cases.append({'station':z,'C':C.tolist(),'R':R.tolist(),'fov':fov,'size':W,'role':'holdout','sourceId':q['id']})
(d/'cases-private.json').write_text(json.dumps(cases,indent=2));print(cases)
