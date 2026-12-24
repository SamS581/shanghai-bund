"""Inspect actual high-resolution training photographs of the river railing,
not semantic masks. Pick source windows before any landmark fitting."""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1);poses=sorted([p for p in json.load(open('capture/poses.json'))['poses'] if p['role']=='holdout'],key=lambda p:p['cameraLocalM'][2]);out=Path('near-rail-held-344');out.mkdir(exist_ok=True)
W,H=1250,760;f=570.;front=np.array([1.,-.52,0.]);front/=np.linalg.norm(front);right=np.array([0.,0.,1.]);up=np.cross(right,front);R=np.stack([right,-up,front]);Y,X=np.mgrid[0:H,0:W].astype('f4');ray=np.stack([(X+.5-W/2)/f,(Y+.5-H/2)/f,np.ones_like(X)],-1)@R
targets=[-179.69,-98.22,-31.1,29.97,69.38,121.39,163.88,281.92];rows=[];grid=Image.new('RGB',(1400,4*455),'#222222');d=ImageDraw.Draw(grid)
for j,z in enumerate(targets):
 p=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));Q=np.array(p['rotationCameraToWorld']);v=ray@Q;n=np.linalg.norm(v,axis=-1);u=np.arctan2(v[...,0],-v[...,2])%(2*np.pi);lat=np.arcsin(np.clip(v[...,1]/n,-1,1))
 with Image.open('full-originals/'+p['id']+'.jpg') as im:I=np.array(im.convert('RGB'));iw,ih=im.size
 photo=cv2.remap(I,(u*iw/(2*np.pi)-.5).astype('f4'),((.5-lat/np.pi)*ih-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);Image.fromarray(photo).save(out/f'rail-{j}.jpg',quality=95);rows.append({'ordinal':j,'photoId':p['id'],'zM':p['cameraLocalM'][2],'cameraWorldM':p['cameraLocalM'],'rotationWorldToCamera':R.tolist(),'intrinsics':[f,f,W/2-.5,H/2-.5],'size':[W,H]})
 img=Image.fromarray(photo).resize((700,425),Image.Resampling.LANCZOS);x=(j%2)*700;y=(j//2)*455;grid.paste(img,(x,y+10));d.text((x+5,y),f'Withheld view at z {p["cameraLocalM"][2]:.1f}m',fill='white')
grid.save(out/'actual-rail-photos.jpg',quality=92);(out/'views.json').write_text(json.dumps(rows,indent=2));print('views',len(rows))
