"""Refine source alpha at native image scale; remove only sky-colored pixels
connected to actual sky exterior. No geometry changed; no holdout used."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
root=Path('east-surfaces-v3');m=json.load(open(root/'east-photo-manifest.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
N=512;T=1536;fov=80;R=np.array(m['sources'][0]['rotationWorldToCamera'])
def rays(n):
 f=n/2/np.tan(np.deg2rad(fov/2));x,y=np.meshgrid((np.arange(n,dtype=np.float32)+.5-n/2)/f,(np.arange(n,dtype=np.float32)+.5-n/2)/f);return np.stack([x,y,np.ones_like(x)],-1)@R
ray=rays(T)
def pano(v,w,h):
 n=np.linalg.norm(v,axis=-1);return (np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*h-.5).astype(np.float32)
x,y=np.meshgrid(np.linspace(-.5,.5,N),np.linspace(-.5,.5,N));B=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1)
def proc(q):
 id=q['id'];p=poses[id];Q=np.array(p['rotationCameraToWorld'],np.float32);im=np.asarray(Image.open('full-originals/'+id+'.jpg'));u,v=pano(ray@Q,im.shape[1],im.shape[0]);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 a=np.asarray(Image.open(root/q['colorFile']).convert('RGBA'))[...,3]>128;small=cv2.resize(rgb,(N,N),interpolation=cv2.INTER_AREA).astype(np.float32);ma=cv2.resize(a.astype(np.uint8),(N,N),interpolation=cv2.INTER_NEAREST)>0;top=np.where(ma.any(0),ma.argmax(0),N)
 l=np.asarray(Image.open('capture/train/'+id+'-labels.png'));u0,v0=pano(rays(N)@Q,l.shape[1],l.shape[0]);l=cv2.remap(l,u0,v0,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 sky=(l==10)&(np.arange(N)[:,None]<top[None,:]-12)&(np.arange(N)[:,None]<N*.55)
 if sky.sum()<500:return q
 bb=B[sky][::6];cc=small[sky][::6];keep=np.ones(len(bb),bool)
 for _ in range(4):
  coef=np.linalg.lstsq(bb[keep],cc[keep],rcond=None)[0];e=np.abs(bb@coef-cc).mean(-1);keep=e<max(5,np.quantile(e,.80))
 pred=cv2.resize((B@coef).astype(np.float32),(T,T),interpolation=cv2.INTER_CUBIC);err=np.abs(rgb-pred).mean(-1);thr=float(np.clip(np.quantile(e[keep],.95)*1.9+2,5,12))
 similar=err<thr;num,idx,stat,_=cv2.connectedComponentsWithStats(similar.astype(np.uint8),8);sk=~a&(np.arange(T)[:,None]<T*.6)&similar;touch=np.unique(idx[sk]);touch=touch[touch!=0];spill=np.isin(idx,touch);alpha=a&~spill
 # Discard tiny isolated source components outside real connected skyline.
 num,idx,stat,_=cv2.connectedComponentsWithStats(alpha.astype(np.uint8),8);smallids=np.flatnonzero(stat[:,4]<45);smallids=smallids[smallids!=0];alpha&=~np.isin(idx,smallids)
 if alpha.sum()<.55*a.sum():alpha=a
 Image.fromarray(np.dstack([rgb,alpha.astype(np.uint8)*255]),'RGBA').save(root/q['colorFile'],quality=95,method=3)
 q['trimmedSkyPixels']=int(a.sum()-alpha.sum());q['validTexturePixels']=int(alpha.sum());print(id,q['trimmedSkyPixels'],flush=True);return q
with ThreadPoolExecutor(max_workers=2) as pool:m['sources']=list(pool.map(proc,m['sources']))
json.dump(m,open(root/'east-photo-manifest.json','w'),indent=2);print('removed',sum(q.get('trimmedSkyPixels',0) for q in m['sources']))
