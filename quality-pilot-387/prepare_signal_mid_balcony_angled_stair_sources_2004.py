"""Calibrated source photographs of the mid-balcony stair opening, distinct
from the previously reconstructed northern terminal pier. Separate training/
reserve camera sets. Real source images for marking rail/corner landmarks."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cams=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text())
train=[55,56,59,60,61,62,63,65];reserve=[57,64,66];rows=sorted(train+reserve);W,H,f=1200,900,740.;u,v=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);camray=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1)

cal=[];panel=Image.new('RGB',(3*400,4*324),'#222');dd=ImageDraw.Draw(panel)
for j,i in enumerate(rows):
 yaw={55:.75,56:.65,57:.55,59:0.,60:0.,61:-.60,62:-1.0,63:-1.2,64:-1.3,65:-1.5,66:-1.8}[i];z=np.array([1.,-.37,yaw]);z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]);rays=camray@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
 loc=rays@rot[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));xx=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);crop=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);part='training'if i in train else'reserve';cv2.imwrite(str(R/f'mid-balcony-angled-stair-{part}{i}-private.jpg'),crop);x=j%3*400;y=j//3*324;panel.paste(Image.fromarray(crop[...,::-1]).resize((400,300),Image.Resampling.LANCZOS),(x,y+24));dd.text((x+4,y+4),f'{i} {part}',fill='white');cal.append({'row':i,'part':part,'cameraFrame':A.tolist(),'focalPx':f,'principal':[W/2,H/2]})
(R/'mid-balcony-angled-stair-source-camera-private.json').write_text(json.dumps(cal,indent=2));panel.save(R/'mid-balcony-angled-stair-source-contact-private.jpg',quality=92);print('actual mid-balcony training',len(train),'reserve',len(reserve),flush=True)
