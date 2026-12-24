import json,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
p=Path('east-qa-inputs');out=Path('near-water-qa');out.mkdir(exist_ok=True);poses={x['id']:x for x in json.load(open('capture/poses.json'))['poses']};W=512
for c in json.load(open(p/'east-cases.json')):
 id=c['id'];q=poses[id];f=W/2/np.tan(np.deg2rad(c['fov']/2));x,y=np.meshgrid((np.arange(W,dtype=np.float32)+.5-W/2)/f,(np.arange(W,dtype=np.float32)+.5-W/2)/f);R=Rotation.from_quat(np.array(c['view']['quatWXYZ'])[[1,2,3,0]]).as_matrix();world=np.stack([x,y,np.ones_like(x)],-1)@R;world/=np.linalg.norm(world,axis=-1,keepdims=True);v=world@np.array(q['rotationCameraToWorld']);n=np.linalg.norm(v,axis=-1);l=np.asarray(Image.open('capture/holdout/'+id+'-labels.png'));u=(np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*l.shape[1]/(2*np.pi)-.5).astype(np.float32);t=((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*l.shape[0]-.5).astype(np.float32);lab=cv2.remap(l,u,t,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dist=(-5.6-q['cameraLocalM'][1])/np.minimum(world[...,1],-1e-6);h=dist*np.linalg.norm(world[...,::2],axis=-1)
 mask=(h>15)&(h<65)&(world[...,0]>.48)&(world[...,1]<-.07)&np.isin(lab,[0,1,9,255])
 mask=cv2.erode(np.uint8(mask)*255,np.ones((7,7),np.uint8));Image.fromarray(mask).save(out/(id+'-near-water-mask.png'));print(id,int((mask>128).sum()))
