"""Generate exact spherical source crops for the original full 490 m
capture, training and explicitly named independent evaluation views.
Holdouts never used to fit geometry or materials."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');D=json.loads(Z.read('poses.json'));P=D['poses'];C=np.array([q['cameraLocalM']for q in P]);W=900;H=450;f=600.;u,v=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);camray=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1)
# Training-only actual visual diagnosis and independent source-camera holds.
rows=[28,29,30,31,32,34,35,36,37,38,39,40,41,43,44,45,46,47,48,49,50,52,54,55,56,57];rows=[i for i in rows if P[i]['role']=='train'];out=[];sheet=Image.new('RGB',(960,((len(rows)+1)//2)*265),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate(rows):
 q=P[i];assert q['role']=='train';p=C[min(i+3,len(C)-1)]-C[max(i-3,0)];p[1]=0;p/=np.linalg.norm(p)
 # Look primarily along the shore with slight river-facing component.
 z=p+.95*np.array([1.,0.,0.]);z[1]=-.29;z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]);rays=camray@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
 l=rays@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.array(Image.open(io.BytesIO(Z.read(f'{q["role"]}/{q["id"]}-rgb.webp'))).convert('RGB'));hh,ww=im.shape[:2];x=(theta/(2*np.pi)+.5)*ww-.5;y=np.clip((.5-e/np.pi)*hh-.5,0,hh-1);a=np.floor(x).astype(int);b=np.floor(y).astype(int);dx=x-a;dy=y-b;a1=(a+1)%ww;a%=ww;b1=np.minimum(b+1,hh-1);px=im[b,a]*(1-dx)[...,None]*(1-dy)[...,None]+im[b1,a]*(1-dx)[...,None]*dy[...,None]+im[b,a1]*dx[...,None]*(1-dy)[...,None]+im[b1,a1]*dx[...,None]*dy[...,None];pic=Image.fromarray(np.uint8(np.clip(np.round(px),0,255)));pic.save(R/f'original-corridor-next-rail-{i}-{q["role"]}-source-private.jpg',quality=95)
 out.append(dict(row=i,part=q['role'],cameraLocalM=q['cameraLocalM'],cameraFrame=A.tolist(),focalPx=f,principal=[W/2,H/2],resolution=[W,H]))
 if q['role']=='train':
  sheet.paste(pic.resize((480,240)),(480*(j%2),265*(j//2)+20));draw.text((480*(j%2)+4,265*(j//2)+4),f'Training source {i}',fill='white')
sheet.save(R/'original-corridor-next-rail-training-reference-private.jpg',quality=93)
(R/'original-corridor-next-rail-reference-cameras-private.json').write_text(json.dumps(out,indent=2));print('prepared',len(out),'reference views including fixed independent reserves',flush=True)
