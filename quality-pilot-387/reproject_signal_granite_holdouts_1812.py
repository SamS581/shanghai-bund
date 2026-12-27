"""Reproject independent reserve cameras exactly as saved; no source color used for material generation."""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import map_coordinates
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-granite-slab-render-1811';O.mkdir(exist_ok=True);D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');R=D['R'];cameras=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));cams={q['row']:q for q in json.load(open(J/'signal-south-parapet-views-1769/parapet-camera-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(J/'signal-south-parapet-next-1773/parapet-camera-public.json'))['views']if q['row']>=81})
for i in [79,85]:
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);W,H,F=q['W'],q['H'],q['F'];xx,yy=np.meshgrid(np.arange(W),np.arange(H));ray=f+(xx[...,None]-(W-1)/2)*r/F-(yy[...,None]-(H-1)/2)*u/F;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@R[i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cameras[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=th/(2*np.pi)*ww-.5;y=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(rgb).crop((0,490,1100,830)).save(O/f'{i}-reference-private.png')
