"""Generate source-matched oblique/downward training crops of actual pavement.
Calibrated source panorama rays; no reserve source used."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;D=json.load(open(R/'south-native-pavement-atlas-private.json'));Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));center=np.asarray(D['center']);F=np.asarray(D['forward']);U=np.asarray(D['side']);plane=np.asarray(D['plane']);p=center+F*5;z=float((p-center)@plane[:2]+plane[2]+.07);target=np.array([p[0],z,-p[1]]);rows=[78,80,82];W,H=720,540;f=600.;u,v=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);camray=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1);out=[]
for i in rows:
 z=target-C[i];z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]);rays=camray@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
 l=rays@rot[i];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.array(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=(theta/(2*np.pi)+.5)*ww-.5;y=np.clip((.5-e/np.pi)*hh-.5,0,hh-1);a=np.floor(x).astype(int);b=np.floor(y).astype(int);dx=x-a;dy=y-b;a1=(a+1)%ww;a%=ww;b1=np.minimum(b+1,hh-1);k=im[b,a]*(1-dx)[...,None]*(1-dy)[...,None]+im[b1,a]*(1-dx)[...,None]*dy[...,None]+im[b,a1]*dx[...,None]*(1-dy)[...,None]+im[b1,a1]*dx[...,None]*dy[...,None];Image.fromarray(np.uint8(np.clip(np.round(k),0,255))).save(R/f'corrected-deck-close-training{i}-private.jpg',quality=96);out.append(dict(row=i,part='training',cameraFrame=A.tolist(),focalPx=f,principal=[W/2,H/2],resolution=[W,H]))
(R/'corrected-deck-close-training-camera-private.json').write_text(json.dumps(out,indent=2))
