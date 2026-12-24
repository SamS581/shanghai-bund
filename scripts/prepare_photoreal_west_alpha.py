"""Prepare a shared far-west alpha field using frozen training-only stereo.

The far mask is support-conditioned and excludes dynamic/near occluders. This
cannot validate geometry beyond the training seed's observed coverage.
"""
import argparse, io,json,struct,zipfile,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from photoreal_ply import export_ply
from augment_photoreal_seeds import write_cloud

def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('seed',type=Path);p.add_argument('output',type=Path);p.add_argument('--size',type=int,default=1536);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
 cv2.setNumThreads(1);m=json.load(open(a.seed/'manifest.json'));origin=np.array(m['worldOriginM']);seed=np.load(a.seed/'initial.npz');prior=(seed['means']+origin).astype(np.float32)
 out=a.output;N=a.size;S=N//2;f=N/2/np.tan(np.deg2rad(100/2));F=f*S/N
 h,pitch=np.deg2rad(270),np.deg2rad(12);forward=np.array([np.sin(h)*np.cos(pitch),np.sin(pitch),-np.cos(h)*np.cos(pitch)]);right=np.array([np.cos(h),0,np.sin(h)]);up=np.cross(right,forward);M=np.stack([right,-up,forward]);assert abs(np.linalg.det(M)-1)<1e-6
 xx,yy=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f)
 rays=(forward+xx[...,None]*right-yy[...,None]*up).astype(np.float32)
 quat=Rotation.from_matrix(M).as_quat()[[3,0,1,2]]
 for role in ['train','holdout']:
  for d in ['images','sparse/0']:(out/role/d).mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(a.capture) as z:poses=json.load(z.open('poses.json'))['poses']
 train=sorted([q for q in poses if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);h=[q for q in poses if q['role']=='holdout'];rows=train[::2]+h
 ell=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
 def project(ray,w,h):
  r=np.linalg.norm(ray,axis=-1)
  return ((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(ray[...,1]/r,-1,1))/np.pi)*h-.5).astype(np.float32)
 def process(q):
  id=q['id'];role=q['role'];C=np.asarray(q['cameraLocalM']);pc=(prior-C)@M.T;d=pc[:,2];u=np.rint(pc[:,0]/np.maximum(d,1e-3)*F+S/2-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(d,1e-3)*F+S/2-.5).astype(int)
  k=(d>65)&(u>=0)&(u<S)&(v>=0)&(v<S);occ=np.zeros((S,S),np.uint8);occ[v[k],u[k]]=1
  if k.sum()<100:return None
  dense=cv2.morphologyEx(cv2.dilate(occ,ell(7)),cv2.MORPH_CLOSE,ell(11))>0
  broad=cv2.dilate(dense.astype(np.uint8),ell(21))>0
  with zipfile.ZipFile(a.capture) as z:lab=np.asarray(Image.open(io.BytesIO(z.read(role+'/'+id+'-labels.png'))))
  with Image.open(a.originals/(id+'.jpg')) as im:assert im.size==(7680,3840);rgb=np.asarray(im.convert('RGB'))
  world=rays@np.asarray(q['rotationCameraToWorld'],np.float32);u,v=project(world,rgb.shape[1],rgb.shape[0]);color=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  u,v=project(world,lab.shape[1],lab.shape[0]);label=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);lbl=cv2.resize(label,(S,S),interpolation=cv2.INTER_NEAREST)
  # Building class only. Support is intentionally narrower than the full west-facing photo.
  dyn=cv2.dilate(np.uint8((lbl>=11)&(lbl<=18)),ell(7))>0;sem=(lbl==2)&~dyn
  certain=cv2.erode(np.uint8(sem&dense),ell(5))>0
  if certain.sum()<40:return None
  coarse=np.full((S,S),cv2.GC_BGD,np.uint8);coarse[broad&~dyn]=cv2.GC_PR_BGD;coarse[(dense|(sem&broad))&~dyn]=cv2.GC_PR_FGD;coarse[certain]=cv2.GC_FGD
  small=cv2.resize(color,(S,S),interpolation=cv2.INTER_AREA)
  cv2.grabCut(small,coarse,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),1,cv2.GC_INIT_WITH_MASK)
  alpha=(np.isin(coarse,[cv2.GC_FGD,cv2.GC_PR_FGD])&broad&~dyn);count,labels,stats,_=cv2.connectedComponentsWithStats(alpha.astype(np.uint8),8);keep=stats[:,cv2.CC_STAT_AREA]>=12;keep[0]=False;alpha=cv2.resize(np.uint8(keep[labels])*255,(N,N),interpolation=cv2.INTER_NEAREST)
  opaque=int((alpha==255).sum())
  if opaque<500:return None
  img=np.dstack([np.where(alpha[...,None]>0,color,0).astype(np.uint8) if role=='train' else color,alpha]);name=f'{id}_270_12.png';Image.fromarray(img,'RGBA').save(out/role/'images'/name,compress_level=2)
  print(role,id,opaque,flush=True);return {'photoId':id,'role':role,'name':name,'quatWXYZ':quat.tolist(),'translation':(-M@(C-origin)).tolist(),'cameraWorldM':C.tolist(),'heading':270,'pitch':12,'opaquePixels':opaque,'originalResolution':True}
 with ThreadPoolExecutor(max_workers=a.workers) as ex:views=[r for r in ex.map(process,rows) if r is not None]
 export_ply(a.seed/'initial.npz',out/'train/init.ply');write_cloud(out/'train/sparse/0',seed['means'],np.uint8(np.clip(seed['sh'][:,0]*.28209479177387814+.5,0,1)*255+.5))
 for role in ['train','holdout']:
  folder=out/role/'sparse/0';vv=[q for q in views if q['role']==role];assert vv
  (folder/'cameras.txt').write_text(f'1 PINHOLE {N} {N} {f:.10f} {f:.10f} {N/2-.5:.10f} {N/2-.5:.10f}\n')
  with open(folder/'cameras.bin','wb') as fp:fp.write(struct.pack('<QiiQQdddd',1,1,1,N,N,f,f,N/2-.5,N/2-.5))
  with open(folder/'images.bin','wb') as fp:
   fp.write(struct.pack('<Q',len(vv)))
   for i,q in enumerate(vv):fp.write(struct.pack('<i7di',i+1,*q['quatWXYZ'],*q['translation'],1));fp.write(q['name'].encode()+b'\0');fp.write(struct.pack('<Q',0))
 t=[v for v in views if v['role']=='train'];h=[v for v in views if v['role']=='holdout'];assert not {v['photoId'] for v in t}&{v['photoId'] for v in h}
 report={'source':m['source'],'worldOriginM':origin.tolist(),'size':N,'fovDegrees':100,'trainingPanoramas':len(t),'holdoutPanoramas':len(h),'trainingViews':len(t),'holdoutViews':len(h),'seedPoints':len(prior),'views':views,'limits':'Support-conditioned west building mask; foreground occlusions and depth are ambiguous. Holdout RGB excluded from training. Candidate distant geometry, not a complete west skyline.'}
 (out/'manifest.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='views'},flush=True)
if __name__=='__main__':main()
