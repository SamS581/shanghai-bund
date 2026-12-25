"""Rectify only frozen public training panorama crops of observed vendor
structures; source masks/people remain excluded from any asset."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');out=p/'kiosk-training-427';out.mkdir(exist_ok=True);poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and 107<q['cameraLocalM'][2]<134],key=lambda q:q['cameraLocalM'][2])
N=800;f=N/2/np.tan(np.deg2rad(50));front=np.array([1,-.44,0.],np.float32);front/=np.linalg.norm(front);right=np.array([0,0,1.],np.float32);up=np.cross(right,front);R=np.stack([right,-up,front]);Y,X=np.mgrid[:N,:N].astype('f4');r=((X+.5-N/2)/f)[...,None]*right+((Y+.5-N/2)/f)[...,None]*(-up)+front
rows=[];contact=Image.new('RGB',(400*4,426*((len(poses)+3)//4)),'white');draw=ImageDraw.Draw(contact)
for k,q in enumerate(poses):
 local=r@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi
 img=np.asarray(Image.open('full-originals/'+q['id']+'.jpg').convert('RGB'));rgb=cv2.remap(img,(u*img.shape[1]-.5).astype('f4'),(v*img.shape[0]-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);Image.fromarray(rgb).save(out/(q['id']+'.jpg'),quality=93)
 rows.append({'key':q['id'],'cameraWorldM':q['cameraLocalM'],'rotationWorldToCamera':R.tolist(),'focal':f,'principal':[N/2,N/2],'imageSize':[N,N]})
 x=k%4*400;y=k//4*426;contact.paste(Image.fromarray(rgb).resize((400,400)),(x,y));draw.text((x+8,y+403),f"{k} | z={q['cameraLocalM'][2]:.1f}",fill='black')
(out/'manifest.json').write_text(json.dumps(rows,indent=2));contact.save(out/'contact.jpg',quality=90)
