"""Train one shared far-city alpha field in the geographic frame.
Use actual original 7680x3840 photographs with frozen entire-photo roles.
Only visible architecture pixels are opaque. Sky, river and other areas become
transparent targets (not ignored masks), supported in pinned Brush v0.3.0.
No holdout RGB is available to the training package.
"""
import argparse,hashlib,io,json,struct,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from photoreal_ply import export_ply
from augment_photoreal_seeds import write_cloud
C0=.28209479177387814
def project(ray,w,h):
 r=np.linalg.norm(ray,axis=-1)
 return ((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(ray[...,1]/r,-1,1))/np.pi)*h-.5).astype(np.float32)
def init_model(source,origin,cam,out):
 old=np.load(source/'resume.npz');new=np.load(source/'train/initial.npz')
 xyz=np.concatenate([old['xyz'],new['xyz']]);axes=np.concatenate([old['axes'],new['axes']])
 assert np.linalg.det(axes).min()>.99
 scale=np.concatenate([old['scale'],new['scale']]);distance=np.linalg.norm(xyz-cam,axis=1)
 # Legacy rasterizer capped projected Gaussian size in screen space. Translate that
 # to an approximate world scale cap before the new standard rasterizer.
 cap=np.maximum(.2,distance*(2.48/440.44221455)*1.5);scale*=np.minimum(1,cap/scale.max(1))[:,None]
 v=cam-old['xyz'];v/=np.linalg.norm(v,axis=1,keepdims=True)
 logits=old['dc']+np.einsum('ncd,nd->nc',old['sh'],v);color=np.concatenate([1/(1+np.exp(-np.clip(logits,-12,12))),new['color']])
 opacity=np.concatenate([old['opacity'],np.full(len(new['xyz']),.4)]).clip(.001,.999)
 quat=Rotation.from_matrix(axes).as_quat()[:,[3,0,1,2]];sh=np.zeros((len(xyz),9,3),np.float32);sh[:,0]=(color-.5)/C0
 model=out/'initial-standard.npz'
 np.savez_compressed(model,means=(xyz-origin).astype(np.float32),scales=np.log(scale).astype(np.float32),quats=quat.astype(np.float32),opacities=np.log(opacity/(1-opacity)).astype(np.float32),sh=sh,step=np.array(0))
 export_ply(model,out/'train/init.ply');write_cloud(out/'train/sparse/0',(xyz-origin).astype(np.float32),(color.clip(0,1)*255+.5).astype(np.uint8))
 return dict(points=len(xyz),oldTrainedPoints=len(old['xyz']),newMeasuredPoints=len(new['xyz']),worldScaleCap='1.5*2.48*distance/440.4422; approximates legacy 640px screen cap',appearance='Legacy logit view-dependent colors evaluated at representative training camera, converted to standard DC; retraining required.',origin=origin.tolist(),medianCamera=cam.tolist())
def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('skyline',type=Path);p.add_argument('origin',type=Path);p.add_argument('out',type=Path);p.add_argument('--size',type=int,default=1536);p.add_argument('--workers',type=int,default=3);p.add_argument('--allow-lowres',action='store_true');a=p.parse_args();cv2.setNumThreads(1)
 meta=json.load(open(a.skyline/'train/manifest.json'));origin=np.array(json.load(open(a.origin))['worldOriginM']);N=a.size;f=N/2/np.tan(np.deg2rad(meta['fovVerticalDeg']/2))
 front=np.array(meta['directionWorld']);right=np.array([0.,0.,1.]);up=np.cross(right,front);M=np.stack([right,-up,front]);assert abs(np.linalg.det(M)-1)<1e-5
 xx,yy=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f)
 rays=front+xx[...,None]*right+yy[...,None]*(-up)
 tset={str(x['id']) for x in meta['train']};hset={str(x['id']) for x in meta['heldoutCameras']};assert not tset&hset
 for role in ['train','holdout']:
  for d in ['images','sparse/0']:(a.out/role/d).mkdir(parents=True,exist_ok=True)
 # Separate zip handles per thread; acquire manifest may be incomplete while files arrive.
 with zipfile.ZipFile(a.capture) as z:rows=json.load(z.open('poses.json'))['poses']
 rows=[q for q in rows if q['id'] in tset|hset];assert {q['id'] for q in rows if q['role']=='train'}==tset and {q['id'] for q in rows if q['role']=='holdout'}==hset
 seed=init_model(a.skyline,origin,np.median([q['cameraLocalM'] for q in rows if q['role']=='train'],axis=0),a.out)
 prior=np.concatenate([np.load(a.skyline/'resume.npz')['xyz'],np.load(a.skyline/'train/initial.npz')['xyz']]).astype(np.float32)
 def refine_silhouette(color,label,dynamic,C):
  # Use a broad projected support envelope to exclude disconnected sky errors
  # in the older equirectangular semantic segmentation. Actual color edges
  # determine the silhouette in the uncertain band via GrabCut.
  S=N//2;F=f*S/N;pc=(prior-C)@M.T;depth=pc[:,2];ux=np.rint(pc[:,0]/np.maximum(depth,1e-3)*F+S/2-.5).astype(int);uy=np.rint(pc[:,1]/np.maximum(depth,1e-3)*F+S/2-.5).astype(int)
  k=(depth>180)&(ux>=0)&(ux<S)&(uy>=0)&(uy<S);occupied=np.zeros((S,S),np.uint8);occupied[uy[k],ux[k]]=1
  ell=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
  dense=cv2.morphologyEx(cv2.dilate(occupied,ell(5)),cv2.MORPH_CLOSE,ell(7))>0
  broad=cv2.dilate(dense.astype(np.uint8),ell(25))>0
  semantic=cv2.resize(np.uint8(np.isin(label,[2,3,5,6,7])&~dynamic),(S,S),interpolation=cv2.INTER_NEAREST)>0
  certain=cv2.erode(np.uint8(semantic&broad),ell(5))>0
  # Prevent an unsupported top-of-image label from forcing false opaque sky.
  coarse=np.full((S,S),cv2.GC_BGD,np.uint8);coarse[broad]=cv2.GC_PR_BGD;coarse[dense|(semantic&broad)]=cv2.GC_PR_FGD;coarse[certain]=cv2.GC_FGD
  if certain.sum()<50:return cv2.resize(np.uint8(semantic&broad)*255,(N,N),interpolation=cv2.INTER_NEAREST)
  small=cv2.resize(color,(S,S),interpolation=cv2.INTER_AREA);bg=np.zeros((1,65),np.float64);fg=np.zeros((1,65),np.float64)
  cv2.grabCut(small,coarse,None,bg,fg,1,cv2.GC_INIT_WITH_MASK)
  alpha=(np.isin(coarse,[cv2.GC_FGD,cv2.GC_PR_FGD])&broad)
  # Remove disconnected tiny specks, retain thin structures supported by multiple pixels.
  count,labels,stats,_=cv2.connectedComponentsWithStats(alpha.astype(np.uint8),8);keep=stats[:,cv2.CC_STAT_AREA]>=8;keep[0]=False;alpha=keep[labels]
  return cv2.resize(np.uint8(alpha)*255,(N,N),interpolation=cv2.INTER_NEAREST)

 def process(q):
  id=q['id'];role=q['role'];assert (id in tset)==(role=='train')
  fn=a.originals/(id+'.jpg');native=fn.exists()
  with zipfile.ZipFile(a.capture) as z:
   lab=np.asarray(Image.open(io.BytesIO(z.read(role+'/'+id+'-labels.png'))))
   if native:
    with Image.open(fn) as im:
     im.load();assert im.size==(7680,3840);rgb=np.asarray(im.convert('RGB'))
   elif a.allow_lowres:rgb=np.array(Image.open(io.BytesIO(z.read(role+'/'+id+'-rgb.webp'))).convert('RGB'))
   else:return None
  world=rays@np.asarray(q['rotationCameraToWorld']);u,v=project(world,rgb.shape[1],rgb.shape[0]);color=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  lu,lv=project(world,lab.shape[1],lab.shape[0]);lbl=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
  # Static building silhouette; avoid pedestrian/vehicle edges and any below-horizon label errors.
  dynamic=cv2.dilate(np.uint8((lbl>=11)&(lbl<=18)),np.ones((9,9),np.uint8))>0
  building=(lbl==2)&~dynamic&(rays[...,1]>-.02)
  # Alpha target rather than ignore mask so skyline cannot leak into the sky.
  # Shape prior from semantic label is conservative, coarse boundaries remain imperfect.
  alpha=refine_silhouette(color,lbl,dynamic,np.asarray(q['cameraLocalM'],np.float32))
  # Preserve hard silhouettes in training; unpremultiplied RGB is what Brush expects.
  im=np.dstack([np.where(alpha[...,None]>0,color,0).astype(np.uint8) if role=='train' else color,alpha]);name=f'{id}_90_8.png';folder=a.out/role
  Image.fromarray(im,'RGBA').save(folder/'images'/name,compress_level=2)
  # Heldout RGB also retained separately for comparison on eligible building pixels;
  # the viewer is never trained using the holdout archive.
  C=np.array(q['cameraLocalM']);quat=Rotation.from_matrix(M).as_quat()[[3,0,1,2]]
  row={'photoId':id,'role':role,'name':name,'quatWXYZ':quat.tolist(),'translation':(-M@(C-origin)).tolist(),'cameraWorldM':C.tolist(),'heading':90,'pitch':8,'opaquePixels':int((alpha==255).sum()),'originalResolution':native}
  print(role,id,'native' if native else 'lowres',row['opaquePixels'],flush=True);return row
 with ThreadPoolExecutor(max_workers=a.workers) as ex:views=[v for v in ex.map(process,rows) if v is not None]
 for role in ['train','holdout']:
  folder=a.out/role/'sparse/0';vv=[v for v in views if v['role']==role];assert vv
  (folder/'cameras.txt').write_text(f'1 PINHOLE {N} {N} {f:.10f} {f:.10f} {N/2-.5:.10f} {N/2-.5:.10f}\n')
  with open(folder/'cameras.bin','wb') as f0:f0.write(struct.pack('<QiiQQdddd',1,1,1,N,N,f,f,N/2-.5,N/2-.5))
  with open(folder/'images.bin','wb') as f0:
   f0.write(struct.pack('<Q',len(vv)))
   for i,q in enumerate(vv):f0.write(struct.pack('<i7di',i+1,*q['quatWXYZ'],*q['translation'],1));f0.write(q['name'].encode()+b'\0');f0.write(struct.pack('<Q',0))
 t=[v for v in views if v['role']=='train'];h=[v for v in views if v['role']=='holdout'];assert not {v['photoId'] for v in t}&{v['photoId'] for v in h}
 result={'source':meta['source']+'; original privacy-blurred 7680x3840 panorama exports','worldOriginM':origin.tolist(),'size':N,'fovDegrees':meta['fovVerticalDeg'],'trainingPanoramas':len(t),'holdoutPanoramas':len(h),'trainingViews':len(t),'holdoutViews':len(h),'nativeTrain':sum(v['originalResolution'] for v in t),'nativeHoldout':sum(v['originalResolution'] for v in h),'seedPoints':seed['points'],'seed':seed,'views':views,'limits':'Shared far skyline only. Alpha targets from actual image edges constrained to broad projected training-only 3D skyline support; labels and occluded portions ambiguous. Heldout masks are support-conditioned (not independent shape ground truth). All training photos prior-frozen, holdout RGB separate. Legacy field converted approximately, not claimed equivalent.'}
 (a.out/'manifest.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='views'},flush=True)
if __name__=='__main__':main()
