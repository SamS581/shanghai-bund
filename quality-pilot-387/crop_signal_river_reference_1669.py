"""Generate rectilinear calibrated river-facing training crops, for inspection
only; never composite the reference into a rendered walkthrough."""
import numpy as np,json
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
P=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493'; O=P/'signal-river-source-reference-1669';O.mkdir(exist_ok=True)
a=np.load(P/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=a['C'];R=a['R'];cam=json.load(open(P/'west-full-feature-refine-1559/camera-list-1559-private.json'));files={f.stem:f for d in ('original-panoramas-1497','original-panoramas-1504')for f in(P/d).glob('*.jpg')}
cfg=json.load(open(P/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));target=np.array(cfg['targetXYZ']);c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=target-c0
W,H,F=900,600,600
def norm(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
for i in (62,65,70):
 if cam[i]['id'] not in files: continue
 f=norm(delta);r=norm(np.cross(f,[0,1,0]));u=np.cross(r,f)
 xx,yy=np.meshgrid(np.arange(W)+.5-W/2,H/2-(np.arange(H)+.5));ray=norm(f+xx[:,:,None]/F*r+yy[:,:,None]/F*u);loc=ray@R[i]
 im=np.asarray(Image.open(files[cam[i]['id']]).convert('RGB'));h,w=im.shape[:2];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(loc[...,1]);mx=th/(2*np.pi)*w-.5;my=np.clip((.5-el/np.pi)*h-.5,0,h-1);rgb=np.stack([map_coordinates(im[:,:,j],(my,mx),order=1,mode='wrap')for j in range(3)],axis=-1);Image.fromarray(rgb).save(O/f'source{i}-river-private.jpg',quality=94)
 print(i,C[i].tolist(),(C[i]+delta).tolist())
