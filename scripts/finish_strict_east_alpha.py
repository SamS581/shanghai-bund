"""Further local sky rejection before integrating the skyline mesh. Source
sky color is compared at the same image location, not inferred from a holdout."""
import json,numpy as np,cv2
from scipy.ndimage import distance_transform_edt
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
out=Path('east-surfaces-strict');m=json.load(open(out/'east-photo-manifest.json'));poses={p['id']:p for p in json.load(open('capture/poses.json'))['poses']};N=512;S=1536;R=np.asarray(m['sources'][0]['rotationWorldToCamera']);f=N/2/np.tan(np.deg2rad(40));x,y=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f);ray=np.stack([x,y,np.ones_like(x)],-1)@R
def proc(q):
 id=q['id'];Q=np.asarray(poses[id]['rotationCameraToWorld']);l=np.array(Image.open('capture/train/'+id+'-labels.png'));v=ray@Q;n=np.linalg.norm(v,axis=-1);u=(np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*l.shape[1]/(2*np.pi)-.5).astype(np.float32);w=((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*l.shape[0]-.5).astype(np.float32);lab=cv2.remap(l,u,w,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 # Extract original RGB at 512 for local sky comparison.
 im=np.asarray(Image.open('full-originals/'+id+'.jpg'));u=(np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*im.shape[1]/(2*np.pi)-.5).astype(np.float32);w=((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*im.shape[0]-.5).astype(np.float32);coarse=cv2.remap(im,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)
 rgba=np.array(Image.open(out/q['colorFile']).convert('RGBA'));a=rgba[...,3]>128;old=a.sum();known=(lab==10)&(ray[...,1]>.015)
 # Nearest actual sky at essentially the same angular height, independent
 # of segmentation inside the candidate alpha. Remove even disconnected patches.
 if known.sum()>100:
  dist,ix=distance_transform_edt(~known,return_indices=True,sampling=[3,1]);prior=coarse[tuple(ix)];prior=cv2.resize(prior,(S,S),interpolation=cv2.INTER_LINEAR);md=cv2.resize(dist.astype(np.float32),(S,S),interpolation=cv2.INTER_LINEAR)
  color=np.abs(rgba[...,:3].astype(np.float32)-prior).mean(-1);a&=~((md<65)&(color<9.0))
 # Genuine skyline surfaces meet the horizon. Detached wide upper-sky
 # components are not plausible, unlike narrow antenna/tower tip fragments.
 _,idx,stat,_=cv2.connectedComponentsWithStats(a.astype(np.uint8),8);bad=[]
 for i,(x,y,w,h,area) in enumerate(stat):
  if i==0:continue
  if y+h<.24*S or ((y+h)<.47*S and w>60 and w>1.5*h) or area<20:bad.append(i)
 if bad:a&=~np.isin(idx,bad)
 rgba[...,3]=a.astype(np.uint8)*255;Image.fromarray(rgba).save(out/q['colorFile'],quality=95,method=3)
 q['localSkyRemovedPixels']=int(old-a.sum());q['validTexturePixels']=int(a.sum());print(id,q['localSkyRemovedPixels'],flush=True);return q
with ThreadPoolExecutor(max_workers=2) as pool:m['sources']=list(pool.map(proc,m['sources']))
m['limits']+=' Local angular training sky color check and detached high-component removal.';json.dump(m,open(out/'east-photo-manifest.json','w'),indent=2);print('removed',sum(q['localSkyRemovedPixels'] for q in m['sources']),flush=True)
