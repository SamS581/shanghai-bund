"""Generate exact spherical-source matched broad downward crop for each
visible upper-path tile, with two independently chosen training cameras
on opposite sides of its center. No reserve photos in preparation."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));A=json.load(open(R/'connected-upper-path-section-audit-private.json'));fits={d['row']:d for d in json.load(open(R/'connected-upper-path-section-plane-fits-private.json'))};parts={d['row']:d['part']for d in json.load(open(R/'northern-west-extended-camera-private.json'))};P=C[:,[0,2,1]]*[1,-1,1]
W,H=640,480;f=320.;u,v=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);camray=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1);out=[];sheet=Image.new('RGB',(960,len(A['sections'])*265),'#222');draw=ImageDraw.Draw(sheet)
for j,d in enumerate(A['sections']):
 center=np.array(d['center']);F=np.array(d['forward']);pos=np.array(d['visiblePlane']);tr=fits[d['row']]['trainingRows'];assert all(parts[i]=='training' for i in tr)
 along=(P[tr,:2]-center)@F;dist=np.linalg.norm(P[tr,:2]-center,axis=1)
 ids=[]
 for sign in (-1,1):
  cand=[k for k in range(len(tr)) if sign*along[k]>3.5 and dist[k]<27 and dist[k]>5]
  if not cand:cand=[k for k in range(len(tr)) if tr[k] not in ids and dist[k]>3.5]
  if cand:ids.append(tr[min(cand,key=lambda k:abs(dist[k]-9.5))])
 if len(set(ids))<2:ids=sorted(tr,key=lambda i:abs(np.linalg.norm(P[i,:2]-center)-9.5))[:2]
 for k,i in enumerate(ids):
  z=pos[2];target=np.array([center[0],z,-center[1]]);forward=target-C[i];forward/=np.linalg.norm(forward);right=np.cross(forward,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(forward,right);M=np.stack([right,down,forward]);rays=camray@M;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
  l=rays@rot[i];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.array(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=(theta/(2*np.pi)+.5)*ww-.5;y=np.clip((.5-e/np.pi)*hh-.5,0,hh-1);a=np.floor(x).astype(int);b=np.floor(y).astype(int);dx=x-a;dy=y-b;a1=(a+1)%ww;a%=ww;b1=np.minimum(b+1,hh-1);z0=im[b,a]*(1-dx)[...,None]*(1-dy)[...,None]+im[b1,a]*(1-dx)[...,None]*dy[...,None]+im[b,a1]*dx[...,None]*(1-dy)[...,None]+im[b1,a1]*dx[...,None]*dy[...,None]
  key=f'{d["row"]}-{i}';pic=Image.fromarray(np.uint8(np.clip(np.round(z0),0,255)));pic.save(R/f'upper-path-training-{key}-source-private.jpg',quality=95);out.append(dict(key=key,section=d['row'],row=i,part='training',cameraFrame=M.tolist(),focalPx=f,principal=[W/2,H/2],resolution=[W,H]))
  sheet.paste(pic.resize((480,240)),(480*k,j*265+20));draw.text((480*k+4,j*265+3),f'Section {d["row"]} training view {i}',fill='white')
sheet.save(R/'upper-path-training-views-private.jpg',quality=93)
(R/'upper-path-training-cameras-private.json').write_text(json.dumps(out,indent=2));print('prepared',len(out),'training views for',len(A['sections']),'sections',flush=True)
