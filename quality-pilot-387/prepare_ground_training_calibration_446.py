"""Frozen training-only material calibration crops. Static ground pixels
projected from original camera pose and semantic mask, no held-out image.
Calibrated camera height ~4m; walking-eye inspected independently."""
import json,numpy as np,cv2,math
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');out=p/'ground-calibration-446';out.mkdir(exist_ok=True);poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];m=json.load(open('release382/Full-scene/scene-manifest.json'))
N=384;f=N/2/math.tan(math.radians(44));fw=np.array([1.,-.42,0.]);fw/=np.linalg.norm(fw);right=np.array([0,0,1.]);up=np.cross(right,fw);R=np.stack([right,-up,fw]);Y,X=np.mgrid[:N,:N].astype('f4');ray=np.stack([(X+.5-N/2)/f,(Y+.5-N/2)/f,np.ones_like(X)],-1)@R
rows=[]
for k,z in enumerate([-125.,42.,235.]):
 q=min(poses,key=lambda a:abs(a['cameraLocalM'][2]-z));local=ray@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi
 def sample(a,mode):return cv2.remap(a,(u*a.shape[1]-.5).astype('f4'),(v*a.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 I=np.asarray(Image.open(Path('full-originals',q['id']+'.jpg')).convert('RGB'));L=np.asarray(Image.open(Path('capture/train',q['id']+'-labels.png')));rgb=sample(I,cv2.INTER_CUBIC);lab=sample(L,cv2.INTER_NEAREST);mask=np.isin(lab,[0,1])&(ray[...,1]<-.33)&(Y>N*.50)&(X>N*.08)&(X<N*.92)
 mask=cv2.erode(mask.astype('u1'),np.ones((7,7),'u1'))>0;mask&=np.max(rgb,axis=-1)<245
 fn=f'train-ground-{k}';Image.fromarray(rgb).save(out/(fn+'-ref.png'));Image.fromarray(np.uint8(mask)*255).save(out/(fn+'-mask.png'));rows.append({'name':fn,'photoId':q['id'],'cameraWorldM':q['cameraLocalM'],'rotationWorldToCamera':R.tolist(),'fov':88,'pixels':int(mask.sum())})
 print(rows[-1],flush=True)
(out/'cases.json').write_text(json.dumps(rows,indent=2))
