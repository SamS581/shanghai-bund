"""Extract 900x600 calibrated east-looking actual source views.
No source imagery embedded in water. Reference only; candidate reserves 62/70.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import map_coordinates
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-water-reflection-1689';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=D['C'],D['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));delta=np.array(cfg['targetXYZ'])-np.array(cfg['actualWalkingHeightCameraXYZ'])
f=delta/np.linalg.norm(delta);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);W,H,F=900,600,600;X,Y=np.meshgrid(np.arange(W)+.5-W/2,H/2-(np.arange(H)+.5));ray=f+X[:,:,None]/F*r+Y[:,:,None]/F*u;ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
for i in (65,62,70):
 loc=ray@R[i];theta=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));p=J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg";im=np.asarray(Image.open(p).convert('RGB'));h,w=im.shape[:2];mx=theta/(2*np.pi)*w-.5;my=np.clip((.5-el/np.pi)*h-.5,0,h-1)
 src=np.stack([map_coordinates(im[:,:,j],(my,mx),order=1,mode='wrap')for j in range(3)],axis=-1).astype(np.uint8);Image.fromarray(src).save(O/f'source{i}-east-photo-private.jpg',quality=95)
