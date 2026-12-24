"""Native skyline silhouette candidate using angular sky color, semantic
training seeds and edge-aware GrabCut. Keep the existing measured/inferred
mesh and prohibit unsupported/dynamic source pixels. No holdout inputs."""
import json,numpy as np,cv2
from scipy.ndimage import distance_transform_edt, binary_fill_holes
from pathlib import Path
from PIL import Image,ImageDraw
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
src=Path('east-surfaces-v3');strict=Path('east-surfaces-strict');out=Path('east-silhouette-v4');out.mkdir(exist_ok=True)
m=json.load(open(src/'east-photo-manifest.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};N=768;S=1536;R=np.array(m['sources'][0]['rotationWorldToCamera']);f=N/2/np.tan(np.deg2rad(40));xx,yy=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f);ray=np.stack([xx,yy,np.ones_like(xx)],-1)@R
Y,X=np.meshgrid(np.linspace(-.5,.5,N),np.linspace(-.5,.5,N),indexing='ij');B=np.stack([np.ones_like(X),X,Y,X*X,X*Y,Y*Y],-1)
def proc(q):
 id=q['id'];p=poses[id];assert p['role']=='train';Q=np.array(p['rotationCameraToWorld']);raw=np.asarray(Image.open(strict/q['colorFile']).convert('RGBA'));rgb=raw[:,:,:3];small=cv2.resize(rgb,(N,N),interpolation=cv2.INTER_AREA);broad=np.asarray(Image.open(src/q['colorFile']).convert('RGBA'))[:,:,3]>128;allowed=cv2.resize(np.uint8(broad),(N,N),interpolation=cv2.INTER_NEAREST)>0
 l=np.asarray(Image.open('capture/train/'+id+'-labels.png'));v=ray@Q;n=np.linalg.norm(v,axis=-1);u=(np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*l.shape[1]/(2*np.pi)-.5).astype(np.float32);w=((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*l.shape[0]-.5).astype(np.float32);lab=cv2.remap(l,u,w,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 building=(lab==2)&allowed;top=np.where(building.any(0),building.argmax(0),N);sy=(lab==10)&(np.arange(N)[:,None]<top[None,:]-15)&(ray[...,1]>.04)
 if sy.sum()<500:return q
 A=B[sy][::12];C=small[sy][::12].astype(float);keep=np.ones(len(A),bool)
 for _ in range(4):
  coef=np.linalg.lstsq(A[keep],C[keep],rcond=None)[0];e=np.abs(A@coef-C).mean(-1);keep=e<max(3,np.quantile(e,.86))
 pred=B@coef;err=np.abs(small.astype(float)-pred).mean(-1);t=float(np.clip(np.quantile(e[keep],.96)*2+2,6,13))
 # Source sky posterior: confident background from high sky consistency,
 # nearest actual known sky in adjacent columns, and protected original masks.
 dt,ix=distance_transform_edt(~sy,return_indices=True,sampling=[3,1]);local=small[tuple(ix)];diff=np.abs(small.astype(float)-local).mean(-1);skyLike=((err<t)&(diff<13))|((diff<7)&(dt<100))
 knownSky=(lab==10)&skyLike&(ray[...,1]>.007)
 strictMask=cv2.resize(np.uint8(raw[:,:,3]>128),(N,N),interpolation=cv2.INTER_NEAREST)>0
 g=np.full((N,N),cv2.GC_BGD,np.uint8);g[allowed]=cv2.GC_PR_FGD;g[allowed&skyLike]=cv2.GC_PR_BGD;g[knownSky]=cv2.GC_BGD
 fg=cv2.erode(np.uint8(strictMask),np.ones((3,3),np.uint8))>0;g[fg&~skyLike]=cv2.GC_FGD
 try:
  cv2.grabCut(small,g,None,np.zeros((1,65),float),np.zeros((1,65),float),2,cv2.GC_INIT_WITH_MASK)
  inside=(g==cv2.GC_FGD)|(g==cv2.GC_PR_FGD)
 except cv2.error:inside=strictMask
 inside=(inside|strictMask)&allowed&~knownSky
 # Fill only small enclosed omissions, not the open sky. Keep components
 # connected to a static facade seed; preserve tall thin antenna.
 holes=binary_fill_holes(inside)&~inside
 num,L,st,_=cv2.connectedComponentsWithStats(holes.astype(np.uint8),8)
 fill=np.flatnonzero(st[:,4]<250);fill=fill[fill!=0];inside|=np.isin(L,fill)&allowed
 num,L,st,_=cv2.connectedComponentsWithStats(inside.astype(np.uint8),8);touch=np.unique(L[strictMask&inside]);touch=touch[touch!=0];inside&=np.isin(L,touch)
 alpha= broad&(cv2.resize(np.uint8(inside),(S,S),interpolation=cv2.INTER_LINEAR)>.5)
 old=raw[:,:,3]>128;alpha|=old # never regress explicitly strict source support
 Image.fromarray(np.dstack([rgb,alpha.astype(np.uint8)*255]),'RGBA').save(out/q['colorFile'],quality=95,method=1)
 q['v4RecoveredPixels']=int((alpha&~old).sum());q['validTexturePixels']=int(alpha.sum());print(id,q['v4RecoveredPixels'],flush=True);return q
with ThreadPoolExecutor(max_workers=2) as pool:m['sources']=list(pool.map(proc,m['sources']))
m['limits']+=' V4 adds edge-aware source-only silhouette recovery to strict masks; old geometry depths unchanged.';json.dump(m,open(out/'east-photo-manifest.json','w'),indent=2)
print('recovered',sum(q.get('v4RecoveredPixels',0) for q in m['sources']),flush=True)
