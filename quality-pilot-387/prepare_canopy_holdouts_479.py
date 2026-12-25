"""Predeclare three reserved photos and new camera headings for canopy coverage.
Training depth map fit never includes any of these whole-photo holdouts."""
import numpy as np,cv2,json,math
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/canopy-holdout-479');p.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];N=512;y,x=np.mgrid[:N,:N].astype('f4');f=.5/math.tan(math.radians(44));rows=[]
for k,(z,theta0) in enumerate([(92.93,180),(142.73,180),(49.75,-90)]):
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));theta=math.radians(theta0);fw=np.array([math.cos(theta),.045,math.sin(theta)]);fw/=np.linalg.norm(fw);right=np.array([-math.sin(theta),0,math.cos(theta)]);up=np.cross(right,fw);R=np.stack([right,-up,fw]);r=np.stack([((x+.5)/N-.5)/f,((y+.5)/N-.5)/f,np.ones_like(x)],-1)@R;local=r@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi
 def sample(a,mode):return cv2.remap(a,(u*a.shape[1]-.5).astype('f4'),(v*a.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 rgb=sample(np.asarray(Image.open(Path('capture/holdout',q['id']+'-rgb.webp')).convert('RGB')),cv2.INTER_LINEAR);lab=sample(np.asarray(Image.open(Path('capture/holdout',q['id']+'-labels.png'))),cv2.INTER_NEAREST)
 veg=cv2.erode((lab==8).astype('u1'),np.ones((3,3),'u1'))>0;veg&=(y<365)
 static=cv2.erode(np.isin(lab,[0,1,2,3,8,10]).astype('u1'),np.ones((3,3),'u1'))>0
 key=f'canopy-{k}';Image.fromarray(rgb).save(p/(key+'-ref.png'));Image.fromarray(veg.astype('u1')*255).save(p/(key+'-mask.png'));Image.fromarray(static.astype('u1')*255).save(p/(key+'-static-mask.png'));rows.append({'key':key,'photoId':q['id'],'role':q['role'],'cameraWorldM':q['cameraLocalM'],'rotationWorldToCamera':R.tolist(),'fov':88.,'size':[N,N],'maskPixels':int(veg.sum()),'staticPixels':int(static.sum()),'headingDegreesFromEast':theta0})
(p/'cases.json').write_text(json.dumps(rows,indent=2));print([(q['key'],q['maskPixels'],q['staticPixels']) for q in rows])
