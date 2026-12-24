"""Conservative training-only removal of photo sky that leaked into local
western depth meshes. Preserve the depth/geometry and all non-sky surfaces.
"""
import json,numpy as np,cv2
from scipy.ndimage import distance_transform_edt
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
src=Path('west-surfaces-v2');out=Path('west-surfaces-strict');out.mkdir(exist_ok=True)
m=json.load(open(src/'west-photo-manifest.json'));poses={p['id']:p for p in json.load(open('capture/poses.json'))['poses']};N=512;S=1536;R=np.asarray(m['sources'][0]['rotationWorldToCamera']);f=N/2/np.tan(np.deg2rad(50));x,y=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f);ray=np.stack([x,y,np.ones_like(x)],-1)@R
def proc(q):
 id=q['id'];p=poses[id];assert p['role']=='train';Q=np.asarray(p['rotationCameraToWorld']);l=np.array(Image.open('capture/train/'+id+'-labels.png'));v=ray@Q;n=np.linalg.norm(v,axis=-1)
 def uv(W,H):return (np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*W/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*H-.5).astype(np.float32)
 u,w=uv(l.shape[1],l.shape[0]);lab=cv2.remap(l,u,w,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 im=np.asarray(Image.open('full-originals/'+id+'.jpg'));u,w=uv(im.shape[1],im.shape[0]);coarse=cv2.remap(im,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)
 rgba=np.array(Image.open(src/q['colorFile']).convert('RGBA'));alpha=rgba[...,3]>128;old=alpha.sum();known=(lab==10)&(ray[...,1]>.025)
 if known.sum()>100:
  dist,ix=distance_transform_edt(~known,return_indices=True,sampling=[3,1]);prior=cv2.resize(coarse[tuple(ix)],(S,S),interpolation=cv2.INTER_LINEAR);md=cv2.resize(dist.astype(np.float32),(S,S),interpolation=cv2.INTER_LINEAR)
  color=np.abs(rgba[...,:3].astype(np.float32)-prior).mean(-1);up=cv2.resize(np.uint8(ray[...,1]>.025),(S,S),interpolation=cv2.INTER_NEAREST)>0;sky=cv2.resize(np.uint8(known),(S,S),interpolation=cv2.INTER_NEAREST)>0
  alpha&=~(sky|((md<35)&(color<8.)&up))
 rgba[...,3]=alpha.astype(np.uint8)*255;Image.fromarray(rgba).save(out/q['colorFile'],quality=95,method=1);q['localSkyRemovedPixels']=int(old-alpha.sum());q['validTexturePixels']=int(alpha.sum());print(id,q['localSkyRemovedPixels'],flush=True);return q
with ThreadPoolExecutor(max_workers=2) as pool:m['sources']=list(pool.map(proc,m['sources']))
m['limits']+=' Training-only local angular sky-color rejection.';m['inferredAlternateLighting']=True
json.dump(m,open(out/'west-photo-manifest.json','w'),indent=2);print('removed',sum(q['localSkyRemovedPixels'] for q in m['sources']),flush=True)
