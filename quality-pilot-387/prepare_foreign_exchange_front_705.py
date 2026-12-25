"""Actual original panorama perspective crops centered around Shanghai Foreign Exchange entire front facade,
all from explicitly designated training cameras. Retain exact calibrated
projection for silhouette evidence. No holdout images used."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image
cv2.setNumThreads(1);p=Path('quality-pilot-387');out=p/'foreign-exchange-front-705';out.mkdir(exist_ok=True)
poses=json.load(open('capture/poses.json'))['poses'];tr=[q for q in poses if q['role']=='train'];target=np.array([-62.0,15.8,8.7]);W=H=1440;f=.5/np.tan(np.deg2rad(38));xx,yy=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);v=np.stack([(xx/W-.5)/f,(yy/H-.5)/f,np.ones((H,W))],axis=-1);v/=np.linalg.norm(v,axis=-1,keepdims=True);rows=[]
for z in [-85,-60,-35,-15,5,25,45,65,85]:
 q=min(tr,key=lambda x:abs(x['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);r=v@R;cam=np.array(q['rotationCameraToWorld']);rc=r@cam
 lon=np.mod(np.arctan2(rc[...,0],-rc[...,2])/(2*np.pi),1.);lat=np.arcsin(np.clip(rc[...,1],-1,1));u=lon;vv=.5-lat/np.pi
 im=np.asarray(Image.open(Path('native-route-train')/(q['id']+'.jpg')).convert('RGB'));h,w=im.shape[:2];img=cv2.remap(im,(u*w-.5).astype('f4'),(vv*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);key=f'view-{z}';Image.fromarray(img).save(out/(key+'.jpg'),quality=96)
 rows.append({'key':key,'id':q['id'],'role':'train','cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'intrinsicsNormalized':[float(f),float(f),.5,.5],'imageSize':[W,H]})
(out/'manifest.json').write_text(json.dumps({'sources':rows},indent=2));print('trained crops',len(rows))
