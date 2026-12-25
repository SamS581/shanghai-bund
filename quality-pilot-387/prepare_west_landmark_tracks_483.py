"""Native calibrated training crops for measured Customs House clock tower
and HSBC dome. Camera aim only chooses crop; actual 3D landmark fit follows
manual image observations, with reserved whole-photo evaluation later."""
import json,numpy as np,cv2,math
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/west-landmarks-483');p.mkdir(exist_ok=True);poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];N=1024;y,x=np.mgrid[:N,:N].astype('f4');f=.5/math.tan(math.radians(34));rows=[]
for typ,T,stations in [('customs',[-65,55,120],[55,90,130,170,210]),('hsbc',[-70,31,202],[110,150,190,230,270])]:
 for k,z in enumerate(stations):
  q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.asarray(q['cameraLocalM']);fw=np.asarray(T)-C;fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fw);R=np.stack([right,-up,fw]);ray=np.stack([((x+.5)/N-.5)/f,((y+.5)/N-.5)/f,np.ones_like(x)],-1)@R;local=ray@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=np.arctan2(local[...,0],-local[...,2])%(2*np.pi)/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi
  im=np.asarray(Image.open(Path('full-originals',q['id']+'.jpg')).convert('RGB'));rgb=cv2.remap(im,(u*im.shape[1]-.5).astype('f4'),(v*im.shape[0]-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);key=f'{typ}-{k}';fn=p/(key+'.jpg');Image.fromarray(rgb).save(fn,quality=95,subsampling=0);rows.append({'key':key,'target':typ,'photoId':q['id'],'role':'train','cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'intrinsicsNormalized':[f,f,.5,.5],'imageSize':[N,N],'source':'andreymaznyak / Mapillary CC BY-SA4.0'})
(p/'manifest.json').write_text(json.dumps({'sources':rows},indent=2));print(len(rows),'calibrated native crops')
