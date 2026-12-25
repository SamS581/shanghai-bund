"""Crop native training panoramas around rough crown position using a
published 198m tower height and first three calibrated high-point rays.
No heldout source used in initial center or landmark calibration."""
from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np,cv2
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'bund-center-871';d.mkdir(exist_ok=True)
pose=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];X=np.array([-272.09,181.,546.14]);W=768;H=768;fov=32.;f=.5*W/np.tan(np.deg2rad(fov/2));yy,xx=np.mgrid[:H,:W];rays=np.stack([(xx+.5-W/2)/f,(yy+.5-H/2)/f,np.ones_like(xx)],-1);rays/=np.linalg.norm(rays,axis=-1,keepdims=True);rows=[]
for z in [15,60,100,130,160,175,183,199,220,245,275,300,330,360,390,420,450,480]:
 q=min(pose,key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);fw=X-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);a=rays@R@np.array(q['rotationCameraToWorld']);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
 src=Path('native-route-train')/(q['id']+'.jpg')
 if not src.exists():src=Path('capture/train')/(q['id']+'-rgb.webp')
 im=np.asarray(Image.open(src).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);Image.fromarray(rgb).save(d/f'crown-{z}.jpg',quality=94);rows.append({'key':z,'sourceId':q['id'],'role':'train','cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'imageSize':[W,H],'focalPx':f})
(d/'manifest-private.json').write_text(json.dumps(rows,indent=2));grid=Image.new('RGB',(1200,1200),'black');g=ImageDraw.Draw(grid)
for i,r in enumerate(rows):
 im=Image.open(d/f"crown-{r['key']}.jpg");im=im.crop((160,140,610,590)).resize((240,240));x=i%5*240;y=i//5*280;grid.paste(im,(x,y+24));g.text((x+6,y+4),str(r['key']),fill='white')
grid.save(d/'training-contacts-private.jpg',quality=94)
