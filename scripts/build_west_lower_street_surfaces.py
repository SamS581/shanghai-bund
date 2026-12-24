"""Build local west-facing photo-textured static surfaces using frozen calibrated
training panoramas only. Fill small depth holes within a semantic class; never
treat the interpolated vertices as measured stereo. Rendering is limited to the
nearby camera path; no people or moving vehicles in the textures."""
import json,struct,os
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import distance_transform_edt,median_filter
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
root=Path('capture');out=Path('west-surfaces-v2');out.mkdir(exist_ok=True)
poses=json.load(open(root/'poses.json'))['poses'];train=sorted([q for q in poses if q['role']=='train'],key=lambda q:q['cameraLocalM'][2])
m=json.load(open('release230/Full-scene/scene-manifest.json'));profile=json.load(open('west-border-profile.json'));nodes=profile['nodes'];path=np.array(sorted(m['splat']['routePointsM'],key=lambda x:x[2]));g=m['pavement']
def gy(x,z):
 A,B,C=g['planeYXZ'];h=A*x+B*z+C
 for b in g.get('planeBands',[]):
  A,B,C=b['planeYXZ'];l,u=b['blendZ'];w=np.clip((z-l)/(u-l),0,1);w=w*w*(3-2*w);h=h*(1-w)+w*(A*x+B*z+C)
 return h
def border(z):return np.interp(z,path[:,2],path[:,0])+np.interp(z,[n['zM'] for n in nodes],[n['smoothOffsetM'] for n in nodes])
def drop(z):return np.interp(z,[n['zM'] for n in nodes],[n['smoothDropM'] for n in nodes])
origin=np.asarray(m['splat']['sceneOriginM']);N=448;T=1536;FOV=100;f=N/2/np.tan(np.deg2rad(FOV/2));fx=T/2/np.tan(np.deg2rad(FOV/2))
R=np.array([[0,0,-1],[0,-1,0],[-1,0,0]],np.float32)
xx,yy=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f)
ray=np.stack([xx,yy,np.ones_like(xx)],-1)@R
X,Y=np.meshgrid((np.arange(T,dtype=np.float32)+.5-T/2)/fx,(np.arange(T,dtype=np.float32)+.5-T/2)/fx)
texray=np.stack([X,Y,np.ones_like(X)],-1)@R
def pano(ray,w,h):
 n=np.linalg.norm(ray,axis=-1);u=(np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5
 v=(.5-np.arcsin(np.clip(ray[...,1]/np.maximum(n,1e-7),-1,1))/np.pi)*h-.5
 return u.astype(np.float32),v.astype(np.float32)
def decode(q):
 id=q['id'];C=np.array(q['cameraLocalM'],np.float32);Q=np.asarray(q['rotationCameraToWorld'],np.float32)
 d=np.load(root/'depth'/f'{id}.npz');h,w=d['shape'];ix=d['index'];az=(ix%w+.5)/w*2*np.pi;el=(.5-(ix//w+.5)/h)*np.pi
 rays=np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1)
 world=C+(rays@Q.T)*d['depth'][:,None]
 lab=np.array(Image.open(root/'train'/f'{id}-labels.png').resize((w,h),Image.Resampling.NEAREST)).ravel()[ix]
 # Static architecture/vegetation, exclude road/pavement (handled separately).
 k=np.isin(lab,[0,1,2,3,4,5,6,7,8,9])&(d['depth']>2)&(d['depth']<150)
 return world[k].astype(np.float32),lab[k],d['agree'][k]
cache={q['id']:decode(q) for q in train}
selected=[];last=-1e6
for q in train:
 z=q['cameraLocalM'][2]
 if z-last>=7.5:selected.append(q);last=z
if selected[-1]!=train[-1]:selected.append(train[-1])
def build(q):
 id=q['id'];C=np.array(q['cameraLocalM'],np.float32);Q=np.asarray(q['rotationCameraToWorld'],np.float32)
 lab0=np.asarray(Image.open(root/'train'/f'{id}-labels.png'));u,v=pano(ray@Q,lab0.shape[1],lab0.shape[0])
 lab=cv2.remap(lab0,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 dyn=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((5,5),np.uint8))>0
 # Infer lower sidewalk and road geometry behind the measured border only.
 # Iterative ray/ground intersection on a regionally estimated lower surface.
 # These are not measured depth pixels, and never extend into the upper promenade.
 rz=ray[...,2];rx=ray[...,0];ry=ray[...,1]
 D0=np.clip((gy(C[0],C[2])-drop(C[2])-C[1])/np.minimum(ry,-.015),0,180)
 for _ in range(3):
  px=C[0]+rx*D0;pz=C[2]+rz*D0
  D0=np.clip((gy(px,pz)-drop(pz)-C[1])/np.minimum(ry,-.015),0,180)
 px=C[0]+rx*D0;pz=C[2]+rz*D0
 lower=np.isin(lab,[0,1])&~dyn&(ry<-.015)&(D0>4)&(D0<100)&(px<border(pz)-1.2)
 valid=(np.isin(lab,[2,3,4,5,6,7,8,9])|lower)&~dyn
 # Own depths take precedence. Nearby corroborated points fill sparse pixels,
 # only where current source's semantic class agrees and projected depth is sane.
 dep=np.full((N,N),np.inf,np.float32);own=np.zeros((N,N),bool)
 group=lambda l:np.where(np.isin(l,[8,9]),8,np.where(np.isin(l,[2,3,4]),2,l))
 glab=group(lab)
 for k in sorted(train,key=lambda p:abs(p['cameraLocalM'][2]-C[2])):
  if abs(k['cameraLocalM'][2]-C[2])>10:break
  w,l,a=cache[k['id']];p=(w-C)@R.T;z=p[:,2];x=np.rint(p[:,0]/np.maximum(.1,z)*f+N/2-.5).astype(int);y=np.rint(p[:,1]/np.maximum(.1,z)*f+N/2-.5).astype(int)
  ok=(z>2)&(z<140)&(x>=0)&(x<N)&(y>=0)&(y<N);x=x[ok];y=y[ok];z=z[ok];l=l[ok];a=a[ok]
  good=valid[y,x]&(group(l)==glab[y,x]);x=x[good];y=y[good];z=z[good];a=a[good]
  if k['id']==id:
   np.minimum.at(dep,(y,x),z);own[y,x]=True
  else:
   ok=(~own[y,x])&(a>=1);np.minimum.at(dep,(y[ok],x[ok]),z[ok])
 measured=np.isfinite(dep);filled=np.zeros_like(dep);distall=np.full_like(dep,np.inf)
 # Fill only within matching semantics and within neighborhood radius; use
 # larger radius for planar facade than bushes and thin street furniture.
 for klass in np.unique(glab[valid]):
  source=measured&(glab==klass)
  if source.sum()<4:continue
  dist,idx=distance_transform_edt(~source,return_indices=True)
  good=valid&(glab==klass)&(dist<=(33 if klass==2 else 15 if klass==8 else 6))
  vals=dep[tuple(idx)];filled[good]=vals[good];distall[good]=dist[good]
 # Fill lower photographed road pixels from the explicitly inferred ground
 # plane when stereo is absent. Keep measured only where geometrically plausible.
 road=lower&((filled<=0)|(np.abs(filled-D0)>np.maximum(1.5,D0*.14)))
 filled[road]=D0[road];distall[road]=5
 # Keep direct observations and smooth inferred depth only where interpolation
 # does not cross a 3D discontinuity.
 smooth=median_filter(filled,size=3);ok=(filled>0)&(smooth>0)&(abs(smooth-filled)<np.maximum(.5,filled*.08))&~measured;filled[ok]=smooth[ok]
 ok=filled>0
 # Regular grid 2x2. Avoid stretching triangles across depth steps.
 step=2;ys=np.arange(0,N,step);xs=np.arange(0,N,step);yy0,xx0=np.meshgrid(ys,xs,indexing='ij')
 dd=filled[yy0,xx0];good=ok[yy0,xx0];p=ray[yy0,xx0]*dd[...,None]+C-origin
 ids=np.arange(dd.size).reshape(dd.shape);faces=[]
 for j in [(ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]),(ids[:-1,1:],ids[1:,:-1],ids[1:,1:])]:
  tri=np.stack(j,-1).reshape(-1,3);z=dd.ravel()[tri];keep=good.ravel()[tri].all(1)&((z.max(1)-z.min(1))<np.maximum(.50,.075*z.mean(1)))
  faces.append(tri[keep])
 face=np.concatenate(faces);used=np.unique(face);lut=np.full(dd.size,-1,np.int32);lut[used]=np.arange(len(used));face=lut[face].astype('<u4')
 if len(face)<500:return None
 # Mask per-pixel dynamic classes at native crop resolution, also mask holes.
 with Image.open('full-originals/'+id+'.jpg') as im:rgb=np.asarray(im.convert('RGB'))
 U,V=pano(texray@Q,rgb.shape[1],rgb.shape[0]);tex=cv2.remap(rgb,U,V,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 lx,ly=pano(texray@Q,lab0.shape[1],lab0.shape[0]);l=cv2.remap(lab0,lx,ly,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 ma=np.isin(l,[0,1,2,3,4,5,6,7,8,9])&~(cv2.dilate(np.uint8((l>=11)&(l<=18)),np.ones((7,7),np.uint8))>0)
 ma &= cv2.resize(ok.astype(np.uint8),(T,T),interpolation=cv2.INTER_NEAREST)>0
 # Depth buffer for neighboring photo consistency, in perspective z meters.
 depth16=np.uint16(np.clip(filled/150*65535+.5,0,65535));pack=np.dstack([np.uint8(depth16>>8),np.uint8(depth16),np.uint8(np.clip(distall,0,255)),np.uint8(ok)*255])
 name='west-'+id
 with open(out/(name+'.bin'),'wb') as fp:
  fp.write(struct.pack('<II',len(used),face.size));fp.write(p.reshape(-1,3)[used].astype('<f4').tobytes());fp.write(face.tobytes())
 Image.fromarray(np.dstack([tex,ma.astype(np.uint8)*255]),'RGBA').save(out/(name+'.webp'),quality=93,method=3)
 Image.fromarray(pack,'RGBA').save(out/(name+'-depth.png'),compress_level=3)
 report={'id':id,'meshFile':name+'.bin','colorFile':name+'.webp','depthFile':name+'-depth.png','cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'translationLocal':(-R@(C-origin)).tolist(),'intrinsicsNormalized':[f/N,f/N,.5,.5],'vertices':len(used),'triangles':len(face),'measuredDepthPixels':int(measured.sum()),'regularizedDepthPixels':int(ok.sum()-measured.sum()),'inferredLowerRoadPixels':int(road.sum()),'validTexturePixels':int(ma.sum())}
 print(id,len(face),report['measuredDepthPixels'],report['regularizedDepthPixels'],flush=True);return report
with ThreadPoolExecutor(max_workers=2) as pool:rows=[r for r in pool.map(build,selected) if r]
report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0 training-only original 7680x3840 captures','origin':origin.tolist(),'sources':rows,'default':False,'limits':'Near-path localized static surfaces from measured stereo, supplemented by same-class local interpolation and explicit lower road-plane estimate behind the measured hedge boundary. No dynamic people/vehicles. Photo reprojection bounded to source path; independent holdout render validation required.'}
json.dump(report,open(out/'west-photo-manifest.json','w'),indent=2)
print('TOTAL',len(rows),sum(q['triangles'] for q in rows),sum(q['measuredDepthPixels'] for q in rows),sum(q['regularizedDepthPixels'] for q in rows))
