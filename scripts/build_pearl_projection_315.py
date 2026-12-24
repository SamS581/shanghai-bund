"""One calibrated mesh, streamed real training-photo texture projections.
Alpha/depth generated from the physical mesh and strict sky/dynamic masks.
No withheld source is used for textures; CPU novel-view validation only."""
import json,ctypes,struct
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1);O=np.array([58.79286488137843,2.0385003113340723,226.02270036709996]);data=np.load('pearl-313/pearl-model.npz');P=data['vertices'];F=np.ascontiguousarray(data['triangles'],'u4');RGB=np.ascontiguousarray(data['rgb'],'f4');S=768;f=S/2/np.tan(np.radians(42/2))
lib=ctypes.CDLL('/tmp/raster_landmark_312.so');lib.render_color.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
poses=json.load(open('capture/poses.json'))['poses'];train=sorted([q for q in poses if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);hold=sorted([q for q in poses if q['role']=='holdout'],key=lambda q:q['cameraLocalM'][2]);out=Path('pearl-projection-315');out.mkdir(exist_ok=True)
def prepare(q,size):
 C=np.array(q['cameraLocalM']);target=np.array([883.49,250.,-251.7]);fwd=target-C;fwd/=np.linalg.norm(fwd);right=np.cross(fwd,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fwd);R=np.stack([right,-up,fwd]);ff=size/2/np.tan(np.radians(42/2));K=np.array([[ff,0,size/2-.5],[0,ff,size/2-.5],[0,0,1]])
 V,U=np.mgrid[0:size,0:size].astype('f4');ray=np.stack([(U-K[0,2])/ff,(V-K[1,2])/ff,np.ones_like(U)],-1)@R;v=ray@np.asarray(q['rotationCameraToWorld']);n=np.linalg.norm(v,axis=-1);lon=np.arctan2(v[...,0],-v[...,2])%(2*np.pi);lat=np.arcsin(np.clip(v[...,1]/n,-1,1))
 with Image.open('full-originals/'+q['id']+'.jpg') as im:I=np.asarray(im.convert('RGB'));W,H=im.size
 X=(lon*W/(2*np.pi)-.5).astype('f4');Y=((.5-lat/np.pi)*H-.5).astype('f4');rgb=cv2.remap(I,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 pc=(P-C)@R.T;d=pc[:,2];pp=np.ascontiguousarray(np.column_stack([pc[:,:2]/d[:,None]*ff+size/2-.5,d]),'f4');z=np.full((size,size),np.inf,'f4');render=np.zeros((size,size,3),'f4');lib.render_color(pp.ctypes.data,RGB.ctypes.data,F.ctypes.data,len(F),size,size,z.ctypes.data,render.ctypes.data)
 mask=np.isfinite(z);return C,R,K,ray,rgb,z,render,lon,lat,mask
sources=[];rows=[]
for idx,k in enumerate(np.linspace(0,len(train)-1,16).astype(int)):
 q=train[k];assert q['role']=='train';C,R,K,ray,im,z,_,lon,lat,mask=prepare(q,S)
 lab=np.asarray(Image.open('capture/train/'+q['id']+'-labels.png'));H,W=lab.shape;uu=(lon*W/(2*np.pi)-.5).astype('f4');vv=((.5-lat/np.pi)*H-.5).astype('f4')
 cls=cv2.remap(lab,uu,vv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);sky=cv2.erode(np.uint8(lab==10),np.ones((3,3),np.uint8));sky=cv2.remap(sky,uu,vv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
 valid=mask&~sky&~np.isin(cls,[11,12,13,14,15,16,17,18])
 # One pixel interior margin avoids fetching background at a triangle edge.
 valid&=cv2.erode(np.uint8(mask),np.ones((3,3),np.uint8))>0
 depth=np.zeros(z.shape,dtype='u2');depth[valid]=np.rint(np.clip(z[valid]/1600,0,1)*65535).astype('u2')
 name=f'pearl-source-{idx:02d}';photo=name+'.webp';df=name+'-depth.png'
 Image.fromarray(np.dstack([im,np.uint8(valid)*255]),'RGBA').save(out/photo,quality=96,method=4)
 Image.fromarray(np.dstack([np.uint8(depth>>8),np.uint8(depth),np.zeros(depth.shape,'u1'),np.uint8(valid)*255]),'RGBA').save(out/df,compress_level=4)
 rows.append({'id':name,'colorFile':photo,'depthFile':df,'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'translationLocal':(-R@(C-O)).tolist(),'intrinsicsNormalized':[K[0,0]/S,K[1,1]/S,(K[0,2]+.5)/S,(K[1,2]+.5)/S],'supportedPixels':int(valid.sum())})
 sources.append((C,R,K,im.astype('f4')/255,np.where(valid,z,0),valid));print(name,int(valid.sum()),flush=True)
# Model-space novel view: same shape/depth, source texture evaluated from
# target rays. Primary closest, blend secondary only on color agreement.
results=[];grid=Image.new('RGB',(1024,768),'#222222');draw=ImageDraw.Draw(grid)
for j,k in enumerate([3,12,23]):
 q=hold[k];assert q['role']=='holdout';C,R,K,ray,im,z,static,_,_,mask=prepare(q,S)
 yy,xx=np.where(mask);world=ray[yy,xx]*z[yy,xx,None]+C;cols=[];weights=[]
 near=sorted(sources,key=lambda x:np.linalg.norm(x[0]-C))[:3]
 for CC,RR,KK,photo,dep,valid in near:
  pc=(world-CC)@RR.T;d=pc[:,2];u=(pc[:,0]/d*KK[0,0]+KK[0,2]).astype('f4');v=(pc[:,1]/d*KK[1,1]+KK[1,2]).astype('f4')
  ix=np.clip(np.rint(u).astype(int),0,S-1);iy=np.clip(np.rint(v).astype(int),0,S-1);ok=(u>=0)&(v>=0)&(u<S)&(v<S)&valid[iy,ix]&(abs(dep[iy,ix]-d)<np.maximum(3.,d*.009))
  col=cv2.remap(photo,u.reshape(-1,1),v.reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3);cols.append(col);weights.append(ok.astype('f4')/(1+np.linalg.norm(CC-C)/30))
 col=np.stack(cols);weight=np.stack(weights);best=np.argmax(weight,axis=0);first=col[best,np.arange(len(xx))];w=weight*(1-np.clip((np.abs(col-first).mean(-1)-.05)/.15,0,1));keep=w.sum(0)>0;pred=static.copy();pred[yy[keep],xx[keep]]=(col*w[...,None]).sum(0)[keep]/w.sum(0)[keep,None]
 inner=cv2.erode(np.uint8(mask),np.ones((3,3),np.uint8))>0;ref=im.astype('f4')/255;ea=float(np.abs(ref[inner]-static[inner]).mean());eb=float(np.abs(ref[inner]-pred[inner]).mean());results.append({'holdoutOrdinal':k,'fixedInteriorPixels':int(inner.sum()),'staticMAE':ea,'projectedMAE':eb,'photoSupportFraction':float(keep.mean())})
 Y,X=np.where(mask);box=(X.min()-5,Y.min()-5,X.max()+6,Y.max()+6)
 for i,(T,label) in enumerate([(ref,'Withheld photo'),(np.where(mask[...,None],static,.20),'Baked surface'),(np.where(mask[...,None],pred,.20),'Projected colors')]):
  ii=Image.fromarray(np.uint8(np.clip(T,0,1)*255)).crop(box);ii.thumbnail((104,665),Image.Resampling.LANCZOS);x=j*341+i*113;grid.paste(ii,(x+(113-ii.width)//2,35));draw.text((x+1,10),label,fill='white')
 draw.text((j*341+5,720),f'MAE {ea:.3f} → {eb:.3f}',fill='white')
grid.save(out/'holdout-projection.jpg',quality=93)
meta={'source':'Mapillary / andreymaznyak CC BY-SA 4.0; actual 16 training panoramas','origin':O.tolist(),'maxDepthM':1600,'maxSourcesResident':3,'sources':rows,'limits':'Predicted depths from explicitly modeled calibrated tower geometry, not measured depth. Real color projection depth-tested on same shape; unobserved pixels use baked consensus fallback. Training images only.'}
(out/'manifest.json').write_text(json.dumps(meta,indent=2));report={'sources':len(rows),'supportedPixels':sum(r['supportedPixels'] for r in rows),'holdouts':results,'meanBaseline':float(np.mean([r['staticMAE'] for r in results])),'meanProjected':float(np.mean([r['projectedMAE'] for r in results])),'limits':meta['limits']};(out/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
