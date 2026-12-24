"""Bound dense skyline photo layer alpha to the native camera semantic building
silhouette. Recover small glass holes but do not paint large sky patches.
The real Gaussian field remains behind deliberately unsupported pixels."""
from pathlib import Path
import json,shutil,numpy as np,cv2
from PIL import Image
from scipy.ndimage import binary_fill_holes
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
source=Path('east-surfaces-v3');out=Path('east-surfaces-strict');out.mkdir(exist_ok=True)
m=json.load(open(source/'east-photo-manifest.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};S=1536;N=512;FOV=80;R=np.array(m['sources'][0]['rotationWorldToCamera'])
def rays(n):
 f=n/2/np.tan(np.deg2rad(FOV/2));x,y=np.meshgrid((np.arange(n,dtype=np.float32)+.5-n/2)/f,(np.arange(n,dtype=np.float32)+.5-n/2)/f);return np.stack([x,y,np.ones_like(x)],-1)@R
raysS=rays(S);raysN=rays(N);x,y=np.meshgrid(np.linspace(-.5,.5,N),np.linspace(-.5,.5,N));B=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1)
def pano(v,w,h):
 norm=np.linalg.norm(v,axis=-1);return (np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(v[...,1]/norm,-1,1))/np.pi)*h-.5).astype(np.float32)
def proc(q):
 id=q['id'];p=poses[id];assert p['role']=='train';Q=np.array(p['rotationCameraToWorld'],np.float32);l=np.asarray(Image.open('capture/train/'+id+'-labels.png'));u,v=pano(raysN@Q,l.shape[1],l.shape[0]);lab=cv2.remap(l,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 im=np.asarray(Image.open('full-originals/'+id+'.jpg'));u,v=pano(raysS@Q,im.shape[1],im.shape[0]);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 raw=np.asarray(Image.open(source/q['colorFile']).convert('RGBA'));old=raw[...,3]>128;building=(lab==2)&(raysN[...,1]>-.035)
 # Preserve enclosed glass holes, never broad connected sky. Up to 1-2
 # coarse pixels of apparent boundary misclassification are allowed.
 closed=binary_fill_holes(cv2.morphologyEx(np.uint8(building),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))>0)
 tight=cv2.dilate(np.uint8(closed),np.ones((3,3),np.uint8))>0
 alpha=old&(cv2.resize(np.uint8(tight),(S,S),interpolation=cv2.INTER_NEAREST)>0)
 top=np.where(building.any(0),building.argmax(0),N);sky=(lab==10)&(np.arange(N)[:,None]<top[None,:]-10)&(np.arange(N)[:,None]<N*.58)
 small=cv2.resize(rgb,(N,N),interpolation=cv2.INTER_AREA).astype(np.float32)
 if sky.sum()>500:
  bb=B[sky][::5];cc=small[sky][::5];keep=np.ones(len(bb),bool)
  for _ in range(4):
   coef=np.linalg.lstsq(bb[keep],cc[keep],rcond=None)[0];e=np.abs(bb@coef-cc).mean(-1);keep=e<max(5,np.quantile(e,.8))
  pred=cv2.resize((B@coef).astype(np.float32),(S,S),interpolation=cv2.INTER_CUBIC);err=np.abs(rgb-pred).mean(-1);threshold=float(np.clip(np.quantile(e[keep],.95)*1.8+2,5,11))
  similar=err<threshold
  num,idx,stat,_=cv2.connectedComponentsWithStats(similar.astype(np.uint8),8)
  observedSky=(cv2.resize(np.uint8(lab==10),(S,S),interpolation=cv2.INTER_NEAREST)>0)
  # Remove sky-colored components touching real sky; no fallback restores a blob.
  touch=np.unique(idx[observedSky&similar&~alpha]);touch=touch[touch!=0];spill=np.isin(idx,touch)
  alpha&=~spill
 # Remove tiny disconnected patches, preserve real antenna masts attached to tower.
 num,idx,stat,_=cv2.connectedComponentsWithStats(alpha.astype(np.uint8),8);bad=np.flatnonzero(stat[:,4]<20);bad=bad[bad!=0];alpha&=~np.isin(idx,bad)
 Image.fromarray(np.dstack([rgb,alpha.astype(np.uint8)*255]),'RGBA').save(out/q['colorFile'],quality=95,method=3)
 for k in ['meshFile','depthFile']:shutil.copyfile(source/q[k],out/q[k])
 q['strictAlphaRemovedPixels']=int(old.sum()-alpha.sum());q['validTexturePixels']=int(alpha.sum());print(id,q['strictAlphaRemovedPixels'],q['validTexturePixels'],flush=True);return q
with ThreadPoolExecutor(max_workers=2) as pool:m['sources']=list(pool.map(proc,m['sources']))
m['limits']+=' Strict training semantic building silhouette plus connected sky removal; gaps retain the original 3D field.';json.dump(m,open(out/'east-photo-manifest.json','w'),indent=2)
print('removed',sum(q['strictAlphaRemovedPixels'] for q in m['sources']),flush=True)
