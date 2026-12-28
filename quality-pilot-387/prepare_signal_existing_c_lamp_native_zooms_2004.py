"""Native original source zooms for existing measured C fixture reassociation.
Use training-derived gaze prior to locate fixture, not as marks. Newly
withheld source photos excluded from fit. Source images remain private."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cams=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text());fit=json.loads((R/'old-c-lamp-reassociation-fit-private.json').read_text());target=(np.array(fit['points']['top'])+np.array(fit['points']['bottom']))*.5
train=[52,53,54,55,56];reserve=[50,51,57];W=H=440;f=1120.;u,v=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);camray=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1);cal=[]
panel=Image.new('RGB',(4*220,2*244),'#222');dd=ImageDraw.Draw(panel)
for j,i in enumerate(sorted(train+reserve)):
 z=target-C[i];z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]);rays=camray@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
 loc=rays@rot[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None
 xx=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);crop=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);part='training'if i in train else'reserve';cv2.imwrite(str(R/f'old-c-lamp-native-{part}{i}-private.jpg'),crop);x=j%4*220;y=j//4*244;panel.paste(Image.fromarray(crop[...,::-1]).resize((220,220),Image.Resampling.LANCZOS),(x,y+24));dd.text((x+4,y+4),f'{i} {part}',fill='white');cal.append({'row':i,'part':part,'cameraFrame':A.tolist(),'focalPx':f,'principal':[W/2,H/2]})
(R/'old-c-lamp-native-source-camera-private.json').write_text(json.dumps(cal,indent=2));panel.save(R/'old-c-lamp-native-contact-private.jpg',quality=92)
