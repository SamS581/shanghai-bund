"""Convert verified near-static training masks into genuine alpha targets.
Keep actual image RGB and enforce transparent excluded regions rather than
ignoring loss there. Restrict misleading sky labels with projected train-only
stereo seeds and actual sky color at calibrated ray directions.
"""
import argparse,json,shutil,struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
def project(ray,w,h):
 r=np.linalg.norm(ray,axis=-1)
 return ((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(ray[...,1]/np.maximum(r,1e-6),-1,1))/np.pi)*h-.5).astype(np.float32)
def main():
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sky',type=Path);p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=3);a=p.parse_args();cv2.setNumThreads(1)
 m=json.load(open(a.source/'manifest.json'));N=m['size'];S=N//2;f=N/2/np.tan(np.radians(m['fovDegrees']/2));F=f/2;origin=np.array(m['worldOriginM']);sky=np.asarray(Image.open(a.sky/'sky-environment.png').convert('RGB'),np.float32)
 y,x=np.meshgrid((np.arange(S,dtype=np.float32)+.5-S/2)/F,(np.arange(S,dtype=np.float32)+.5-S/2)/F,indexing='ij');cam=np.stack([x,y,np.ones_like(x)],-1)
 with (a.source/'train/sparse/0/points3D.ply').open('rb') as f0:
  while True:
   l=f0.readline()
   if not l:raise ValueError('Invalid near seed cloud')
   if l.strip()==b'end_header':break
  seeds=np.fromfile(f0,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])['xyz'].copy()
 for role in ['train','holdout']:
  (a.out/role/'images').mkdir(exist_ok=True,parents=True);(a.out/role/'sparse/0').mkdir(exist_ok=True,parents=True)
 def proc(v):
  role=v['role'];name=v['name'];stem=Path(name).stem;oldmask=a.source/role/'masks'/((stem if role=='train' else name)+'.png')
  orig=np.asarray(Image.open(oldmask).convert('L'));rgb=np.asarray(Image.open(a.source/role/'images'/name).convert('RGB'))
  quat=np.array(v['quatWXYZ']);R=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix();C=np.array(v['cameraWorldM'])-origin;pc=(seeds-C)@R.T;d=pc[:,2]
  ux=np.rint(pc[:,0]/np.maximum(d,.1)*F+S/2-.5).astype(int);uy=np.rint(pc[:,1]/np.maximum(d,.1)*F+S/2-.5).astype(int);valid=(d>.2)&(d<150)&(ux>=0)&(ux<S)&(uy>=0)&(uy<S)
  occ=np.zeros((S,S),np.uint8);occ[uy[valid],ux[valid]]=1
  # Broad dilation leaves room for newly recovered surface detail, but prevents
  # unsupported top-of-sky label errors from becoming positive alpha targets.
  E=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
  support=cv2.dilate(cv2.morphologyEx(occ,cv2.MORPH_CLOSE,E(5)),E(31))>0
  small=cv2.resize(rgb,(S,S),interpolation=cv2.INTER_AREA).astype(np.float32)
  mask=cv2.resize(orig,(S,S),interpolation=cv2.INTER_NEAREST)>0
  alpha=mask&support
  # Compare against the world-direction sky color built from training photos.
  # Only remove sky-colored pixels connected to pre-existing transparent sky.
  world=cam@R;u,w=project(world,sky.shape[1],sky.shape[0]);pred=cv2.remap(sky,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  skyLike=(np.abs(small-pred).mean(-1)<16)&(world[...,1]>.035)
  n,lab,stats,_=cv2.connectedComponentsWithStats(skyLike.astype(np.uint8),8);outside=(~alpha)&skyLike;touch=np.unique(lab[outside]);touch=touch[touch!=0];alpha&=~np.isin(lab,touch)
  full=cv2.resize(alpha.astype(np.uint8)*255,(N,N),interpolation=cv2.INTER_NEAREST)
  # Small isolated specks are not stable static geometry. Keep thin fixtures
  # where they span several pixels.
  opaque=int((full==255).sum());newname=stem+'.png'
  if role=='train' and opaque<N*N*.001:return None
  if role=='holdout' and opaque<=0:return None
  out=np.dstack([np.where(full[...,None]>0,rgb,0).astype(np.uint8) if role=='train' else rgb,full]);Image.fromarray(out,'RGBA').save(a.out/role/'images'/newname,compress_level=2)
  row={**v,'name':newname,'opaquePixels':opaque,'priorOpaquePixels':int((orig>0).sum()),'originalResolution':True};print(role,newname,opaque,flush=True);return row
 with ThreadPoolExecutor(max_workers=a.workers) as ex:rows=[r for r in ex.map(proc,m['views']) if r is not None]
 for role in ['train','holdout']:
  folder=a.out/role/'sparse/0';views=[v for v in rows if v['role']==role]
  shutil.copyfile(a.source/role/'sparse/0/cameras.bin',folder/'cameras.bin');shutil.copyfile(a.source/role/'sparse/0/cameras.txt',folder/'cameras.txt')
  with (folder/'images.bin').open('wb') as f0:
   f0.write(struct.pack('<Q',len(views)))
   for i,v in enumerate(views):f0.write(struct.pack('<i7di',i+1,*v['quatWXYZ'],*v['translation'],1));f0.write(v['name'].encode()+b'\0');f0.write(struct.pack('<Q',0))
  if role=='train':
   for name in ['points3D.ply','points3D.bin']:shutil.copyfile(a.source/role/'sparse/0'/name,folder/name)
 t=[v for v in rows if v['role']=='train'];h=[v for v in rows if v['role']=='holdout'];assert not {v['photoId'] for v in t}&{v['photoId'] for v in h}
 m.update(views=rows,trainingViews=len(t),holdoutViews=len(h),trainingPanoramas=len({v['photoId'] for v in t}),holdoutPanoramas=len({v['photoId'] for v in h}),limits='Native near alpha targets, existing strict foreground masks intersect broad training-only measured seed support; connected sky-color false labels removed. Holdout masks conditioned on prior support and actual heldout color for scoring only, not independent shape ground truth. Dynamic objects and incomplete stereo remain limitations.')
 (a.out/'manifest.json').write_text(json.dumps(m,indent=2));print({k:v for k,v in m.items() if k!='views'},flush=True)
if __name__=='__main__':main()
