"""Reserve whole-photo poses for two unobstructed north architecture views.
Crops and camera models are independent of the material/geometry training."""
import json,numpy as np,cv2
from PIL import Image
from pathlib import Path
cv2.setNumThreads(1)
p=Path('quality-pilot-387');out=p/'north-architecture-581-actual';out.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];W=H=640
rows=[]
for j,z in enumerate([-179.69,-116.8]):
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);target=np.array([-80,45,-183]);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack((rr,dd,fw));f=W/(2*np.tan(np.radians(65)/2));u,v=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);rays=np.stack(((u-W/2)/f,(v-H/2)/f,np.ones_like(u)),axis=-1)
 im=np.array(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB'));world=rays@R;local=world@np.array(q['rotationCameraToWorld']);n=np.linalg.norm(local,axis=-1)
 U=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi)*im.shape[1]-.5;V=(.5-np.arcsin(np.clip(local[...,1]/n,-1,1))/np.pi)*im.shape[0]-.5
 A=cv2.remap(im,U.astype('f4'),V.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);name=f'holdout-{j}';Image.fromarray(A).save(out/(name+'-ref.jpg'),quality=95)
 rows.append(dict(key=name,sourceID=q['id'],cameraWorldM=C.tolist(),rotationWorldToCamera=R.tolist(),fov=65,z=float(C[2]),sourceRole='whole-photo holdout'))
# Fixed camera geometry, not automatically fit to any heldout color.
(out/'cases-private.json').write_text(json.dumps({'cases':rows},indent=2))
