"""Source-calibrated original crops of long straight guard connecting two
stone lamp piers before the measured curved recess. Independent reserved
source images frozen; current modeled destinations only set gaze direction."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cams=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text());fit=json.loads((R/'old-c-lamp-native-fit-private.json').read_text());P=np.array(fit['points']['top']);P[1]=-1.9;D=np.array([207.3,-1.85,514.7]);target=(P+D)/2
train=[52,53,54,55,56,59];reserve=[51,57,60];W,H=1000,700;f=620.;u,v=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);camray=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1);cal=[]
panel=Image.new('RGB',(3*400,3*304),'#222');dd=ImageDraw.Draw(panel)
for j,i in enumerate(sorted(train+reserve)):
 z=target-C[i];z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]);rays=camray@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
 loc=rays@rot[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None
 xx=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);crop=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);part='training'if i in train else'reserve';cv2.imwrite(str(R/f'cd-straight-guard-{part}{i}-private.jpg'),crop);x=j%3*400;y=j//3*304;panel.paste(Image.fromarray(crop[...,::-1]).resize((400,280),Image.Resampling.LANCZOS),(x,y+24));dd.text((x+4,y+4),f'{i} {part}',fill='white');cal.append({'row':i,'part':part,'cameraFrame':A.tolist(),'focalPx':f,'principal':[W/2,H/2]})
(R/'cd-straight-guard-source-camera-private.json').write_text(json.dumps(cal,indent=2));panel.save(R/'cd-straight-guard-source-contact-private.jpg',quality=92)
