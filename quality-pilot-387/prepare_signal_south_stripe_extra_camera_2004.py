"""Generate additional calibrated public-survey crops on the same geographic
scene basis, training and reserve predeclared. Existing cropped photographs
are not altered. Additional reserve frames are not used in camera or roof fit.
Camera anchor is the independently established Magnolia silhouette."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R']
cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));fit=json.load(open(R/'northern-context-wide-roof-fit-private.json'));target=np.asarray(fit['front']).mean(0)[[0,2,1]]*[1,1,-1]
W,H=1500,600;f=1230.;old={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};rows=[85,87];reserve=set();cal=[]
u,v=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);camray=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1)
for i in rows:
 z=target-C[i];z[1]=0;z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);theta=np.deg2rad(22);z=z*np.cos(theta)-right*np.sin(theta);z[1]=-.0;z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]);rays=camray@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
 l=rays@rot[i];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.array(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=(theta/(2*np.pi)+.5)*ww-.5;y=np.clip((.5-e/np.pi)*hh-.5,0,hh-1);a=np.floor(x).astype(int);b=np.floor(y).astype(int);dx=x-a;dy=y-b;a1=(a+1)%ww;a%=ww;b1=np.minimum(b+1,hh-1);k=im[b,a]*(1-dx)[...,None]*(1-dy)[...,None]+im[b1,a]*(1-dx)[...,None]*dy[...,None]+im[b,a1]*dx[...,None]*(1-dy)[...,None]+im[b1,a1]*dx[...,None]*dy[...,None]
 part='reserve' if i in reserve else 'training';crop=Image.fromarray(np.uint8(np.clip(np.round(k),0,255)));crop.save(R/f'south-stripe-extra-{part}{i}-private.jpg',quality=96);cal.append(dict(row=i,part=part,cameraFrame=A.tolist(),focalPx=f,principal=[W/2,H/2],prefix='south-stripe-extra'));print(i,part,flush=True)
(R/'south-stripe-extra-camera-private.json').write_text(json.dumps(cal,indent=2))
