"""Project calibrated native training panoramas into south/southwest rectilinear
crops for manually identified static architecture corners. No heldout views."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
cv2.setNumThreads(1)
p=Path('quality-pilot-387');out=p/'north-landmarks-575b';out.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
W,H=1400,1000;f=W/(2*np.tan(np.radians(110)/2));u,v=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);rays=np.stack(((u-W/2)/f,(v-H*.75)/f,np.ones_like(u)),axis=-1)
M=[]
for z in [-195,-175,-155,-135,-115,-95]:
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z))
 im=np.array(Image.open(Path('native-route-train')/(q['id']+'.jpg')).convert('RGB'))
 angle=200
 fw=np.array([np.cos(np.radians(angle)),0,np.sin(np.radians(angle))]);rr=np.cross(fw,[0,1,0]);dd=np.cross(fw,rr);R=np.stack((rr,dd,fw));world=rays@R;local=world@np.array(q['rotationCameraToWorld']);n=np.linalg.norm(local,axis=-1)
 U=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi)*im.shape[1]-.5;V=(.5-np.arcsin(np.clip(local[...,1]/n,-1,1))/np.pi)*im.shape[0]-.5
 A=cv2.remap(im,U.astype('f4'),V.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 name=f'view-{z}';Image.fromarray(A).save(out/(name+'.jpg'),quality=94)
 M.append(dict(key=name,photo=q['id'],cameraWorldM=q['cameraLocalM'],rotationWorldToCamera=R.tolist(),imageSize=[W,H],intrinsicsNormalized=[f/W,f/H,.5,.75]))
(out/'manifest.json').write_text(json.dumps({'sources':M},indent=2))
