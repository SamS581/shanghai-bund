"""Generate exact spherical-source matched broad downward crop for each
visible upper-path tile, with two independently chosen training cameras
on opposite sides of its center. No reserve photos in preparation."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));A=json.load(open(R/'connected-upper-path-section-audit-private.json'));fits={d['row']:d for d in json.load(open(R/'connected-upper-path-section-plane-fits-private.json'))};parts={d['row']:d['part']for d in json.load(open(R/'northern-west-extended-camera-private.json'))};P=C[:,[0,2,1]]*[1,-1,1]
W,H=640,480;f=320.;u,v=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);camray=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1);out=[];sheet=Image.new('RGB',(960,3*265),'#222');draw=ImageDraw.Draw(sheet)
reserve={47:48,59:60,65:62}
for j,d in enumerate([a for a in A['sections'] if a['row'] in reserve]):
 center=np.array(d['center']);F=np.array(d['forward']);pos=np.array(d['visiblePlane']);ids=[reserve[d['row']]];assert parts[ids[0]]=='reserve'
 for k,i in enumerate(ids):
  z=pos[2];c0=center.copy()
  if np.linalg.norm(P[i,:2]-center)<5:c0=center+F*5.
  target=np.array([c0[0],z,-c0[1]]);forward=target-C[i];forward/=np.linalg.norm(forward);right=np.cross(forward,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(forward,right);M=np.stack([right,down,forward]);rays=camray@M;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
  l=rays@rot[i];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.array(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=(theta/(2*np.pi)+.5)*ww-.5;y=np.clip((.5-e/np.pi)*hh-.5,0,hh-1);a=np.floor(x).astype(int);b=np.floor(y).astype(int);dx=x-a;dy=y-b;a1=(a+1)%ww;a%=ww;b1=np.minimum(b+1,hh-1);z0=im[b,a]*(1-dx)[...,None]*(1-dy)[...,None]+im[b1,a]*(1-dx)[...,None]*dy[...,None]+im[b,a1]*dx[...,None]*(1-dy)[...,None]+im[b1,a1]*dx[...,None]*dy[...,None]
  key=f'{d["row"]}-{i}';pic=Image.fromarray(np.uint8(np.clip(np.round(z0),0,255)));pic.save(R/f'upper-path-reserve-{key}-source-private.jpg',quality=95);out.append(dict(key=key,section=d['row'],row=i,part='reserve',cameraFrame=M.tolist(),focalPx=f,principal=[W/2,H/2],resolution=[W,H]))
  sheet.paste(pic.resize((480,240)),(480*k,j*265+20));draw.text((480*k+4,j*265+3),f'Section {d["row"]} reserve view {i}',fill='white')
sheet.save(R/'upper-path-reserve-views-private.jpg',quality=93)
(R/'upper-path-reserve-cameras-private.json').write_text(json.dumps(out,indent=2));print('prepared',len(out),'reserve views for',len(A['sections']),'sections',flush=True)
