"""Four explicitly reserved whole-panorama reference crops, same calibrated
pinhole model as training. Heldout color/landmark annotations not used in fit."""
import json,numpy as np,cv2,math
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/west-landmarks-holdout-483');p.mkdir(exist_ok=True);poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];N=512;y,x=np.mgrid[:N,:N].astype('f4');f=.5/math.tan(math.radians(34));rows=[]
for typ,T,stations in [('customs',[-65,55,120],[92.93,142.73]),('hsbc',[-70,31,202],[178.73,229.18])]:
 for k,z in enumerate(stations):
  q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.asarray(q['cameraLocalM']);fw=np.asarray(T)-C;fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fw);R=np.stack([right,-up,fw]);ray=np.stack([((x+.5)/N-.5)/f,((y+.5)/N-.5)/f,np.ones_like(x)],-1)@R;local=ray@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=np.arctan2(local[...,0],-local[...,2])%(2*np.pi)/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi
  def sample(a,mode):return cv2.remap(a,(u*a.shape[1]-.5).astype('f4'),(v*a.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
  rgb=sample(np.asarray(Image.open(Path('capture/holdout',q['id']+'-rgb.webp')).convert('RGB')),cv2.INTER_LINEAR);lab=sample(np.asarray(Image.open(Path('capture/holdout',q['id']+'-labels.png'))),cv2.INTER_NEAREST);key=f'{typ}-{k}';Image.fromarray(rgb).save(p/(key+'-ref.png'));rows.append({'key':key,'target':typ,'photoId':q['id'],'role':'holdout','cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'intrinsicsNormalized':[f,f,.5,.5],'imageSize':[N,N],'fov':68.})
  # Fixed upper architecture mask excludes reference trees and people.
  mask=np.isin(lab,[2,3])&(y<380)&(x>80)&(x<440);mask=cv2.erode(mask.astype('u1'),np.ones((3,3),'u1'))>0;Image.fromarray(mask.astype('u1')*255).save(p/(key+'-mask.png'))
(p/'cases.json').write_text(json.dumps(rows,indent=2));print([r['key'] for r in rows])
