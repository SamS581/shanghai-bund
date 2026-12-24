"""Dense localized photographic skyline surfaces. The depth prior is the
existing learned 3D field; interpolate holes only inside static image
silhouette and label inferred depth. Original training panoramas supply color;
no whole-photo holdout is read. This is a bounded image-based mesh, not a scan."""
import json,struct
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import distance_transform_edt,median_filter,binary_fill_holes
from PIL import Image
from photoreal_ply import import_ply
from photoreal_depth_detail import raster_depth
import torch
cv2.setNumThreads(1);torch.set_num_threads(3)
P=Path('capture');out=Path('east-surfaces-v3');out.mkdir(exist_ok=True)
m=json.load(open('release230/Full-scene/scene-manifest.json'));origin=np.asarray(m['splat']['sceneOriginM']);far=next(t for t in m['splat']['tiles'] if t['kind']=='shared')
field=Path('east-depth-prior.npz')
if not field.exists():import_ply(Path('release230/Full-scene')/far['file'],field)
p0=np.load(field);p={k:p0[k] for k in ['means','scales','quats','opacities','sh']};p['means']=(p['means']+np.array(far['originM'])-origin).astype(np.float32)
poses=json.load(open(P/'poses.json'))['poses'];train=sorted([q for q in poses if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);N=512;T=1536;fov=80;f=N/2/np.tan(np.deg2rad(fov/2));ft=T/2/np.tan(np.deg2rad(fov/2))
# East-facing with slight upward pitch, consistent with actual skyline.
front=np.array([.99034166336,.138647839427,0.],np.float32);right=np.array([0,0,1.],np.float32);up=np.cross(right,front);R=np.stack([right,-up,front])
def rays(n,k):
 x,y=np.meshgrid((np.arange(n,dtype=np.float32)+.5-n/2)/k,(np.arange(n,dtype=np.float32)+.5-n/2)/k);return np.stack([x,y,np.ones_like(x)],-1)@R
ray=rays(N,f);texray=rays(T,ft)
def pano(v,w,h):
 n=np.linalg.norm(v,axis=-1);return (np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*h-.5).astype(np.float32)
sel=[];prev=-1e6
for q in train:
 z=q['cameraLocalM'][2]
 if z-prev>=9:sel.append(q);prev=z
if sel[-1]!=train[-1]:sel.append(train[-1])
lampfiles=['mapillary-route-lamps.json','mapillary-far-south-lamps.json','mapillary-next-south-lamps.json','mapillary-next-north-lamps.json','mapillary-490-south-lamps.json']
lamps=[v for name in lampfiles for v in json.load(open(Path('bund-progress/data/reconstruction')/name))['fixtures']]
rows=[]
for q in sel:
 id=q['id'];C=np.asarray(q['cameraLocalM'],np.float32);Q=np.asarray(q['rotationCameraToWorld'],np.float32);local=C-origin;V=np.eye(4,dtype=np.float32);V[:3,:3]=R;V[:3,3]=-R@local;K=np.array([[f,0,N/2-.5],[0,f,N/2-.5],[0,0,1]],np.float32)
 depth,sig,alpha=raster_depth(p,(id,V,K,None,None),N)
 lab=np.array(Image.open(P/'train'/f'{id}-labels.png'));u,v=pano(ray@Q,lab.shape[1],lab.shape[0]);l=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 dyn=cv2.dilate(np.uint8((l>=11)&(l<=18)),np.ones((5,5),np.uint8))>0
 # Actual sky fit at coarse resolution. Semantic errors (especially glass
 # tower shafts classified as sky) are recovered only near existing architecture.
 im=np.asarray(Image.open('full-originals/'+id+'.jpg'));u0,v0=pano(ray@Q,im.shape[1],im.shape[0]);coarse=cv2.remap(im,u0,v0,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)
 yy0,xx0=np.meshgrid(np.arange(N),np.arange(N),indexing='ij');base=(l==2)&~dyn&(ray[...,1]>-.035)
 top=np.where(base.any(0),base.argmax(0),N);sky=(l==10)&(yy0<top[None,:]-12)&(yy0<N*.60)
 x=(xx0-N/2)/N;y=(yy0-N/2)/N;basis=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1)
 if sky.sum()>500:
  b=basis[sky][::8];c=coarse[sky][::8];keep=np.ones(len(b),bool)
  for _ in range(3):
   co=np.linalg.lstsq(b[keep],c[keep],rcond=None)[0];e=np.abs(b@co-c).mean(-1);keep=e<=max(6,np.quantile(e,.8))
  skyerr=np.abs(basis@co-coarse).mean(-1);nonSky=skyerr>max(6,np.quantile(e[keep],.95)*1.5+2)
 else:nonSky=np.ones_like(base)
 near=distance_transform_edt(~base)<40
 eligible=(ray[...,1]>-.027)&~dyn
 mask=eligible&(base|(nonSky&near))
 mask=binary_fill_holes(cv2.morphologyEx(np.uint8(mask),cv2.MORPH_CLOSE,np.ones((7,5),np.uint8))>0)&eligible
 # Exact measured lamp positions give a conservative exclusion silhouette.
 # The physical lamp is rendered by the near fixtures, not copied into skyline.
 lampMask=np.zeros((N,N),np.uint8)
 for lamp in lamps:
  pc=(np.array(lamp['centerWorldM'])-C)@R.T
  if 1<pc[2]<40:
   radius=max(3,int(f/pc[2]*max(.35,lamp['diameterEstimateM'])*.85))
   px=int(f*pc[0]/pc[2]+N/2);py=int(f*pc[1]/pc[2]+N/2)
   cv2.ellipse(lampMask,(px,py),(radius,max(radius,int(f/pc[2]*lamp['luminousHeightEstimateM']*.8))),0,0,360,1,-1)
   pole0=(np.array(lamp['centerWorldM'])-np.array([0,lamp['heightAboveFittedGroundM'],0])-C)@R.T
   if pole0[2]>0:cv2.line(lampMask,(px,py),(int(f*pole0[0]/pole0[2]+N/2),int(f*pole0[1]/pole0[2]+N/2)),1,max(2,int(f/pc[2]*.11)))
 mask&=lampMask==0
 # "Observed depth" here means rendered learned prior, not an independent survey.
 valid=mask&(depth>120)&(depth<2300)&(sig<np.maximum(30,depth*.12))&(alpha>.45)
 if valid.sum()<250:continue
 dt,idx=distance_transform_edt(~valid,return_indices=True)
 # Retain up to 40 pixels of inferred silhouette depth. The strongest distant
 # landmarks are independently real color from the source; uncertain field depth
 # is explicitly estimated. Only use where adjacent geometry supports the fill.
 fill=mask&(dt<100);D=np.where(fill,depth[tuple(idx)],0).astype(np.float32)
 med=median_filter(D,size=3);k=fill&~valid&(med>0)&(abs(med-D)<np.maximum(20,.12*D));D[k]=med[k]
 ys=np.arange(0,N,2);xs=np.arange(0,N,2);yy,xx=np.meshgrid(ys,xs,indexing='ij');d0=D[yy,xx];ok=d0>0;verts=ray[yy,xx]*d0[...,None]+local
 ids=np.arange(d0.size).reshape(d0.shape);fs=[]
 for a in [(ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]),(ids[:-1,1:],ids[1:,:-1],ids[1:,1:])]:
  tri=np.stack(a,-1).reshape(-1,3);z=d0.ravel()[tri];good=ok.ravel()[tri].all(1)&((z.max(1)-z.min(1))<np.maximum(30,z.mean(1)*.14));fs.append(tri[good])
 faces=np.concatenate(fs);used=np.unique(faces);lut=np.full(d0.size,-1,np.int32);lut[used]=np.arange(len(used));faces=lut[faces].astype('<u4')
 if len(faces)<500:continue
 u,v=pano(texray@Q,im.shape[1],im.shape[0]);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);u,v=pano(texray@Q,lab.shape[1],lab.shape[0]);l2=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 mask2=(texray[...,1]>-.035)&~(cv2.dilate(np.uint8((l2>=11)&(l2<=18)),np.ones((7,7),np.uint8))>0)
 mask2&=cv2.resize(fill.astype(np.uint8),(T,T),interpolation=cv2.INTER_NEAREST)>0
 # Remove robust sky-color spill connected to sky above the facade. Do not use
 # inferred sky elsewhere, to preserve glass facades reflecting the sky.
 small=cv2.resize(rgb,(N,N),interpolation=cv2.INTER_AREA).astype(np.float32);top=np.where(mask.any(0),mask.argmax(0),N);yy0,xx0=np.meshgrid(np.arange(N),np.arange(N),indexing='ij');sky=(yy0<top[None,:]-12)&(yy0<N*.60)
 if sky.sum()>500:
  x=(xx0-N/2)/N;y=(yy0-N/2)/N;basis=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1);b=basis[sky][::8];c=small[sky][::8];keep=np.ones(len(b),bool)
  for _ in range(3):
   co=np.linalg.lstsq(b[keep],c[keep],rcond=None)[0];err=np.abs(b@co-c).mean(-1);keep=err<=max(6,np.quantile(err,.80))
  e=np.abs(basis@co-small).mean(-1);similar=e<np.clip(np.quantile(err[keep],.95)*2+3,7,15);num,ccomp,stats,_=cv2.connectedComponentsWithStats(similar.astype(np.uint8),8);touch=np.unique(ccomp[sky&similar]);touch=touch[touch!=0];spill=np.isin(ccomp,touch);old=mask2.sum();m2=mask2&~(cv2.resize(spill.astype(np.uint8),(T,T),interpolation=cv2.INTER_NEAREST)>0)
  if m2.sum()>.97*old:mask2=m2
 name='east-'+id;depth16=np.uint16(np.clip(D/2400*65535+.5,0,65535));pack=np.dstack([np.uint8(depth16>>8),np.uint8(depth16),np.uint8(np.clip(dt/5.,0,255)),np.uint8(fill)*255])
 with open(out/(name+'.bin'),'wb') as fp:fp.write(struct.pack('<II',len(used),faces.size));fp.write(verts.reshape(-1,3)[used].astype('<f4').tobytes());fp.write(faces.tobytes())
 Image.fromarray(np.dstack([rgb,mask2.astype(np.uint8)*255]),'RGBA').save(out/(name+'.webp'),quality=95,method=3)
 Image.fromarray(pack,'RGBA').save(out/(name+'-depth.png'),compress_level=3)
 row={'id':id,'meshFile':name+'.bin','colorFile':name+'.webp','depthFile':name+'-depth.png','cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'translationLocal':(-R@local).tolist(),'intrinsicsNormalized':[f/N,f/N,.5,.5],'vertices':len(used),'triangles':len(faces),'priorDepthPixels':int(valid.sum()),'inferredDepthPixels':int(fill.sum()-valid.sum()),'validTexturePixels':int(mask2.sum())};rows.append(row);print(id,row['triangles'],row['priorDepthPixels'],row['inferredDepthPixels'],flush=True)
meta={'source':'andreymaznyak / Mapillary CC BY-SA 4.0 native training-only panorama colors, depth inferred from existing Gaussian field','origin':origin.tolist(),'default':False,'minDepthM':120,'maxDepthM':2400,'maxSourceDistanceM':10,'sources':rows,'limits':'Learned depth plus explicitly inferred silhouette completion. No independent measured depth claim. Bounded near capture path; retain original learned model for comparison.'}
json.dump(meta,open(out/'east-photo-manifest.json','w'),indent=2)
print('TOTAL',len(rows),sum(x['triangles'] for x in rows),sum(x['priorDepthPixels'] for x in rows),sum(x['inferredDepthPixels'] for x in rows),flush=True)
