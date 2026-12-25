"""Predeclare two independent whole-photo holdouts facing the southern horizon.
Reference and mask only from reserved panorama, never used for source textures."""
import numpy as np,cv2,json,math
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/south-holdout-469');p.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];N=512;y,x=np.mgrid[:N,:N].astype('f4');f=.5/math.tan(math.radians(44));rows=[]
for k,z in enumerate([-179.7,29.97]):
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));theta=math.radians(90);fw=np.array([math.cos(theta),.055,math.sin(theta)]);fw/=np.linalg.norm(fw);right=np.array([-math.sin(theta),0,math.cos(theta)]);up=np.cross(right,fw);R=np.stack([right,-up,fw]);r=np.stack([((x+.5)/N-.5)/f,((y+.5)/N-.5)/f,np.ones_like(x)],-1)@R;local=r@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi
 def sample(a,mode):return cv2.remap(a,(u*a.shape[1]-.5).astype('f4'),(v*a.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 rgb=sample(np.asarray(Image.open(Path('capture/holdout',q['id']+'-rgb.webp')).convert('RGB')),cv2.INTER_LINEAR);lab=sample(np.asarray(Image.open(Path('capture/holdout',q['id']+'-labels.png'))),cv2.INTER_NEAREST)
 # Far architecture and sky silhouette reference, exclude near foreground.
 slope=r[...,1]/np.linalg.norm(r[...,[0,2]],axis=-1);mask=np.isin(lab,[2,3])&(slope>-.035)&(slope<.70);mask=cv2.erode(mask.astype('u1'),np.ones((3,3),'u1'))>0;mask&=(x<(285 if k==0 else 313))&(y<276)&(y>185)
 key=f'south-{k}';Image.fromarray(rgb).save(p/(key+'-ref.png'));Image.fromarray(mask.astype('u1')*255).save(p/(key+'-mask.png'));rows.append({'key':key,'photoId':q['id'],'role':q['role'],'cameraWorldM':q['cameraLocalM'],'rotationWorldToCamera':R.tolist(),'fov':88.,'size':[N,N],'maskPixels':int(mask.sum())})
(p/'cases.json').write_text(json.dumps(rows,indent=2));print(rows)
