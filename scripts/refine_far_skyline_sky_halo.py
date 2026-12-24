"""Remove connected sky-color spill from the skyline's alpha target.
Fit a robust smooth color surface to actual exposed dusk sky in each capture;
only remove sky-like pixels connected to the unoccluded sky exterior.
This is image-derived silhouette cleanup, not replacement of any geometry.
"""
import argparse,json,math,zipfile,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2
from PIL import Image
from prepare_photoreal_far_skyline import project
def main():
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=3);p.add_argument('--fallback-manifest',type=Path);a=p.parse_args();cv2.setNumThreads(1)
 meta=json.load(open((a.source/'manifest.json') if (a.source/'manifest.json').exists() else a.fallback_manifest));N=meta['size'];S=N//2
 front=np.array([.9903416633605957,.13864783942699432,0]);right=np.array([0.,0.,1.]);up=np.cross(right,front);f=N/2/np.tan(np.radians(meta['fovDegrees']/2));xx,yy=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f);rays=front+xx[...,None]*right-yy[...,None]*up
 with zipfile.ZipFile(a.capture) as z:q={v['id']:v for v in json.load(z.open('poses.json'))['poses']}
 for role in ['train','holdout']:
  folder=a.output/role/'images';folder.mkdir(exist_ok=True,parents=True)
  import shutil
 y,x=np.meshgrid(np.linspace(-1,1,S,dtype=np.float32),np.linspace(-1,1,S,dtype=np.float32),indexing='ij');basis=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y,x*x*y,x*y*y,y*y*y],-1)
 def proc(v):
  id=v['photoId'];role=v['role'];name=v['name'];path=a.source/role/'images'/name
  deadline=time.monotonic()+500
  while True:
   try:
    with Image.open(path) as im:im.load();old=np.asarray(im.convert('RGBA')).copy()
    break
   except (OSError,FileNotFoundError):
    if time.monotonic()>deadline:raise
    time.sleep(1)
  alpha0=cv2.resize(old[...,3],(S,S),interpolation=cv2.INTER_NEAREST)>0
  Q=np.asarray(q[id]['rotationCameraToWorld']);u,w=project(rays@Q,7680,3840)
  with Image.open(a.originals/(id+'.jpg')) as im:rgb=np.asarray(im.convert('RGB'))
  color=cv2.remap(rgb,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);small=cv2.resize(color,(S,S),interpolation=cv2.INTER_AREA).astype(np.float32)
  # Unoccluded pixels above first selected facade, excluding a margin. The
  # polynomial approximates slowly varying clear dusk sky; robust trimming
  # rejects any distant architecture that escaped the prior silhouette mask.
  any_col=alpha0.any(0);edge=np.where(any_col,alpha0.argmax(0),S*.65)
  # Ignore near boundary and sample broad exposed sky only.
  sky_known=(np.arange(S)[:,None]<edge[None,:]-14)&(np.arange(S)[:,None]<S*.56)
  selected=np.flatnonzero(sky_known.reshape(-1))[::12];B=basis.reshape(-1,9)[selected];col=small.reshape(-1,3)[selected]
  if len(selected)<1000:alpha=alpha0
  else:
   keep=np.ones(len(B),bool);coef=None
   for _ in range(4):
    coef=np.linalg.lstsq(B[keep],col[keep],rcond=None)[0];e=np.abs(B@coef-col).mean(1);keep=e<max(6,np.quantile(e,.7))
   pred=basis@coef;err=np.abs(pred-small).mean(-1);res=np.abs(B[keep]@coef-col[keep]).mean(-1);threshold=np.clip(np.quantile(res,.95)*2.4+3,7,19)
   similar=(err<threshold)
   # Only color-matching regions connected to actual sky above foreground can be removed.
   count,idx,stats,_=cv2.connectedComponentsWithStats(similar.astype(np.uint8),8)
   outside=sky_known&similar;touch=np.unique(idx[outside]);touch=touch[touch!=0]
   alpha=alpha0&~np.isin(idx,touch)
   # Preserve a small isolated tower component if sky colors happen to match.
   if alpha.sum()<alpha0.sum()*.35:alpha=alpha0
  full=cv2.resize(np.uint8(alpha)*255,(N,N),interpolation=cv2.INTER_NEAREST)
  rgba=np.dstack([np.where(full[...,None]>0,color,0).astype(np.uint8) if role=='train' else color,full])
  Image.fromarray(rgba,'RGBA').save(a.output/role/'images'/name,compress_level=2)
  out={**v,'opaquePixels':int((full==255).sum()),'priorOpaquePixels':int((old[...,3]==255).sum())};print(id,role,out['priorOpaquePixels'],out['opaquePixels'],flush=True);return out
 with ThreadPoolExecutor(max_workers=a.workers) as ex:rows=list(ex.map(proc,meta['views']))
 until=time.monotonic()+60
 while not (a.source/'manifest.json').exists() and time.monotonic()<until:time.sleep(1)
 refined=json.load(open(a.source/'manifest.json'));meta.update(refined)
 for role in ['train','holdout']:
  shutil.copytree(a.source/role/'sparse',a.output/role/'sparse',dirs_exist_ok=True)
  if role=='train':shutil.copyfile(a.source/role/'init.ply',a.output/role/'init.ply')
 meta['views']=rows;meta['limits']+=' Connected sky-color spill removed by robust per-capture smooth sky fit; remaining boundaries approximate.';(a.output/'manifest.json').write_text(json.dumps(meta,indent=2));print('finished',len(rows),flush=True)
if __name__=='__main__':main()
