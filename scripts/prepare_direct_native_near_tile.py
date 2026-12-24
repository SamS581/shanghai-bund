"""Direct native near-only tile generation from original calibrated 360
captures and frozen training-depth archive. The shared sky/river/pavement
and modeled fixtures are intentionally excluded from local seed geometry.
Train RGB masks isolate relevant static surfaces and holdout alpha is kept
in a separate package. No full-frame joint training against inferred sky.
"""
import argparse,io,json,struct,zipfile,math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from augment_photoreal_seeds import write_cloud
def pano(ray,w,h):
 n=np.linalg.norm(ray,axis=-1);u=(np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(ray[...,1]/np.maximum(n,1e-7),-1,1))/np.pi)*h-.5;return u.astype(np.float32),v.astype(np.float32)
def ray_grid(w,h,index):
 v=(index//w+.5)/h;u=(index%w+.5)/w;az=u*2*np.pi;el=(.5-v)*np.pi;return np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1).astype(np.float32)
def main():
 p=argparse.ArgumentParser();p.add_argument('originals',type=Path);p.add_argument('capture',type=Path);p.add_argument('plan',type=Path);p.add_argument('route',type=Path);p.add_argument('out',type=Path);p.add_argument('--tile',required=True);p.add_argument('--size',type=int,default=1536);p.add_argument('--budget',type=int,default=190000);p.add_argument('--workers',type=int,default=2);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1);N=a.size;S=N//2;f=N/2/np.tan(np.deg2rad(44));F=f/2
 pl=json.load(open(a.plan));tile=next(t for t in pl['tiles'] if t['id']==a.tile);train=set(tile['trainIds']);hold=set(tile['holdoutIds']);assert train and hold and not train&hold
 with zipfile.ZipFile(a.capture) as z:allrows=json.load(z.open('poses.json'))['poses']
 rows=[q for q in allrows if q['id'] in train|hold];assert {q['id'] for q in rows if q['role']=='train'}==train and {q['id'] for q in rows if q['role']=='holdout'}==hold
 path=np.array(sorted([q['cameraLocalM'] for q in allrows if q['role']=='train'],key=lambda c:c[2]));origin=np.median([q['cameraLocalM'] for q in rows if q['role']=='train'],axis=0);tree=cKDTree(path[:,::2]);rd=json.load(open(a.route));g=rd['ground']
 def geom(P):
  x,y,z=P.T;A,B,C=g['planeYXZ'];floor=A*x+B*z+C
  for b in g.get('planeBands',[]):
   A,B,C=b['planeYXZ'];l,h=b['blendZ'];t=np.clip((z-l)/(h-l),0,1);t=t*t*(3-2*t);floor=(1-t)*floor+t*(A*x+B*z+C)
  cx=np.interp(z,path[:,2],path[:,0]);edge0=11.8+(z+63.9)*.045;north=rd['rail']['xAtZMinus64']+rd['rail']['dxDz']*(z+64);t=np.clip((-z-58)/14,0,1);t=t*t*(3-2*t);edge=edge0*(1-t)+north*t
  for key in ['railNorthExtension','railExtension']:
   nodes=rd[key]['nodes'];sel=z<nodes[-1]['zM'] if key=='railNorthExtension' else z>12;edge[sel]=cx[sel]+np.maximum(3.5,np.interp(z[sel],[q['zM'] for q in nodes],[q['offsetM'] for q in nodes]))
  return y-floor,cx,edge
 samples=[];colors=[];votes=[];sourceCounts=[]
 for q in rows:
  if q['role']!='train':continue
  id=q['id'];C=np.array(q['cameraLocalM']);M=np.array(q['rotationCameraToWorld'],np.float32)
  with zipfile.ZipFile(a.capture) as z:d=np.load(io.BytesIO(z.read('depth/'+id+'.npz')));h,w=d['shape'];ix=d['index'];depth=d['depth'];agree=d['agree'];labels=np.asarray(Image.open(io.BytesIO(z.read('train/'+id+'-labels.png'))).resize((w,h),Image.Resampling.NEAREST)).ravel()[ix]
  P=C+(ray_grid(w,h,ix)@M.T)*depth[:,None];height,cx,edge=geom(P)
  ok=(depth>.35)&(depth<135)&np.isin(labels,[2,3,4,5,6,7,8,9])&(height>-.5)&(abs(height)>.18)&(P[:,0]<edge-.80)&~((P[:,0]>cx+1.5)&(height>2.4))
  if not ok.any():continue
  with Image.open(a.originals/(id+'.jpg')) as im:assert im.size==(7680,3840);pix=np.asarray(im.convert('RGB').resize((w,h),Image.Resampling.BOX)).reshape(-1,3)[ix]
  samples.append(P[ok]);colors.append(pix[ok]);votes.append(agree[ok]);sourceCounts.append({'id':id,'nearSupported':int(ok.sum())})
 P=np.concatenate(samples);rgb=np.concatenate(colors);votes=np.concatenate(votes);r=tree.query(P[:,::2],workers=2)[0];vox=np.select([r<8,r<25,r<50],[.045,.075,.13],default=.26)
 keys=np.column_stack([np.floor(P/vox[:,None]).astype(np.int32),np.rint(vox*1000).astype(np.int32)]);_,inv=np.unique(keys,axis=0,return_inverse=True);count=np.bincount(inv);xyz=np.column_stack([np.bincount(inv,weights=P[:,i])/count for i in range(3)]);col=np.column_stack([np.bincount(inv,weights=rgb[:,i])/count for i in range(3)]);keep=(count>=2)|(np.bincount(inv,weights=(votes>=2))>0);xyz=xyz[keep];col=col[keep];r=tree.query(xyz[:,::2],workers=2)[0]
 if len(xyz)>a.budget:
  # Stratification favors pedestrian-scale surfaces. Distant west architecture
  # keeps a meaningful minimum share from actual measured seed distribution.
  rng=np.random.default_rng(2026);w=1/np.maximum(1,r/9);ids=rng.choice(len(xyz),a.budget,replace=False,p=w/w.sum());xyz=xyz[ids];col=col[ids]
 assert len(xyz)>5000,(a.tile,len(xyz));seedWorld=xyz.astype(np.float32);seed=(xyz-origin).astype(np.float32);col=np.uint8(np.clip(col,0,255)+.5)
 print('measured seed',a.tile,len(seed),'from',len(samples),flush=True)
 for role in ['train','holdout']:
  for d in ['images','masks','sparse/0']:(a.out/role/d).mkdir(parents=True,exist_ok=True)
 directions=[];xx,yy=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f)
 for heading,pitch in [(i*60,0) for i in range(6)]+[(i*90,-55) for i in range(4)]:
  h,t=np.deg2rad([heading,pitch]);front=np.array([np.cos(t)*np.sin(h),np.sin(t),-np.cos(t)*np.cos(h)],np.float32);right=np.array([np.cos(h),0,np.sin(h)],np.float32);up=np.cross(right,front);M=np.stack([right,-up,front]);world=front+xx[...,None]*right+yy[...,None]*(-up);directions.append((heading,pitch,M,world))
 def process(q):
  id=q['id'];role=q['role'];C=np.array(q['cameraLocalM'],np.float32);Q=np.array(q['rotationCameraToWorld'],np.float32)
  with Image.open(a.originals/(id+'.jpg')) as im:rgb=np.asarray(im.convert('RGB'));assert rgb.shape[:2]==(3840,7680)
  with zipfile.ZipFile(a.capture) as z:lab=np.asarray(Image.open(io.BytesIO(z.read(role+'/'+id+'-labels.png'))))
  dynamic=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),np.uint8));vr=[]
  for heading,pitch,M,world in directions:
   pc=(seedWorld-C)@M.T;d=pc[:,2];u=np.rint(pc[:,0]/np.maximum(d,.1)*F+S/2-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(d,.1)*F+S/2-.5).astype(int);valid=(d>.2)&(d<150)&(u>=0)&(u<S)&(v>=0)&(v<S)
   occ=np.zeros((S,S),np.uint8);occ[v[valid],u[valid]]=1
   ell=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n));sup=cv2.dilate(cv2.morphologyEx(occ,cv2.MORPH_CLOSE,ell(5)),ell(27))>0
   lx,ly=pano(world@Q,lab.shape[1],lab.shape[0]);l=cv2.remap(lab,lx,ly,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dyn=cv2.remap(dynamic,lx,ly,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
   sem=(dyn==0)&np.isin(l,[2,3,4,5,6,7,8,9]);mask=cv2.resize(sup.astype(np.uint8),(N,N),interpolation=cv2.INTER_NEAREST).astype(bool)&sem
   mask=cv2.erode(np.uint8(mask)*255,np.ones((5,5),np.uint8));count=int((mask>0).sum());threshold=int(N*N*(.005 if role=='train' else .001))
   if count<threshold:continue
   a0,b0=pano(world@Q,rgb.shape[1],rgb.shape[0]);im=cv2.remap(rgb,a0,b0,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);stem=f'{id}_{heading}_{pitch}';name=stem+('.jpg' if role=='train' else '.png');out=a.out/role
   if role=='train':Image.fromarray(im).save(out/'images'/name,quality=94,subsampling=0);Image.fromarray(mask).save(out/'masks'/(stem+'.png'))
   else:Image.fromarray(np.dstack([im,mask]),'RGBA').save(out/'images'/name,compress_level=3)
   q0=Rotation.from_matrix(M).as_quat()[[3,0,1,2]];t=-M@(C-origin);vr.append({'name':name,'photoId':id,'role':role,'heading':heading,'pitch':pitch,'quatWXYZ':q0.tolist(),'translation':t.tolist(),'cameraWorldM':C.tolist(),'maskPixels':count})
  print(a.tile,role,id,len(vr),flush=True);return vr
 with ThreadPoolExecutor(max_workers=a.workers) as ex:views=[v for chunk in ex.map(process,rows) for v in chunk]
 for role in ['train','holdout']:
  d=a.out/role/'sparse/0';vv=[v for v in views if v['role']==role];(d/'cameras.txt').write_text(f'1 PINHOLE {N} {N} {f} {f} {N/2-.5} {N/2-.5}\n');(d/'images.txt').write_text(''.join(f'{i+1} '+' '.join(str(x) for x in v['quatWXYZ']+v['translation'])+' 1 '+v['name']+'\n\n' for i,v in enumerate(vv)))
  with open(d/'cameras.bin','wb') as fp:fp.write(struct.pack('<QiiQQdddd',1,1,1,N,N,f,f,N/2-.5,N/2-.5))
  with open(d/'images.bin','wb') as fp:
   fp.write(struct.pack('<Q',len(vv)))
   for i,v in enumerate(vv):fp.write(struct.pack('<i7di',i+1,*v['quatWXYZ'],*v['translation'],1));fp.write(v['name'].encode()+b'\0');fp.write(struct.pack('<Q',0))
  if role=='train':write_cloud(d,seed,col)
 m={'source':'andreymaznyak / Mapillary CC BY-SA 4.0 original 7680x3840 privacy-blurred survey, frozen training roles','tile':tile['id'],'coreZ':tile['coreZ'],'worldOriginM':origin.tolist(),'fovDegrees':88,'size':N,'trainingViews':sum(v['role']=='train' for v in views),'holdoutViews':sum(v['role']=='holdout' for v in views),'trainingPanoramas':len(train),'holdoutPanoramas':len(hold),'seedPoints':len(seed),'sourceNearSamples':len(P),'views':views,'limits':'Actual near-only source images and strictly training-stereo-derived near geometry. Support-conditioned masks exclude unsupported pixels; heldout alpha is not independent silhouette survey. Estimated fixtures and fitted pavement separate.'};(a.out/'manifest.json').write_text(json.dumps(m,indent=2));print({k:v for k,v in m.items() if k!='views'},flush=True)
if __name__=='__main__':main()
