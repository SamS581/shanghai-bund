"""Refine original corridor deck outline using triangulated lamp-pier axes
with inferred pier bases. Bake a full-context source-supported
ground atlas on the corrected physical mesh, preserving holes.
"""
import json,numpy as np,zipfile,io,warnings
from functools import lru_cache
from pathlib import Path
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.ndimage import map_coordinates,gaussian_filter
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-fourth-deck-private.json'));P=json.load(open(R/'original-corridor-fourth-pier-selected-private.json'))
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C=np.array([q['cameraLocalM'] for q in poses]);cs=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,[0,2]],axis=0),axis=-1))]
V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));rail=np.array(D['rail']);shore=np.array(D['shore']);land=np.array(D['landedge']);u=shore[:,:2]-rail[:,:2];u/=np.linalg.norm(u,axis=1)[:,None]
# Fit projected pier offsets, then substitute bounded interpolation between source shade axes.
xp=[ss[0]];fp=[0.]
for p in P:
 q=p['base'];assert q['medianPx']<5;i=int(np.argmin(abs(ss-q['station'])));xp.append(q['station']);fp.append(float((np.array(q['world'])[:2]-rail[i,:2])@u[i]))
if xp[-1]<ss[-1]-0.001:xp.append(ss[-1]);fp.append(fp[-1])
off=PchipInterpolator(xp,fp)(ss)

# Shift river edge only; preserve land edge and measured transverse plane.
delta=off[:,None]*u;cross=land[:,:2]-shore[:,:2];slope=(land[:,2]-shore[:,2])/np.maximum(np.linalg.norm(cross,axis=1),.01);shift3=np.column_stack([delta,-off*slope])
rail+=shift3;shore+=shift3;v=V+shift3[:,None,:]*(1-np.linspace(0,1,31)[None,:,None])
previous=json.load(open(R/'original-corridor-third-refined-deck-private.json'));seam=float(np.max(np.linalg.norm(v[0]-np.asarray(previous['vertices']).reshape(-1,31,3)[-1],axis=1)));width=np.linalg.norm(land[:,:2]-shore[:,:2],axis=1)
assert seam<1e-8 and width.min()>5., (seam,width.min())

S,Y=np.meshgrid(ss,np.linspace(0,1,31),indexing='ij')
uv=np.stack([(S-ss[0])/(ss[-1]-ss[0]),1-Y],-1);metric=np.stack([S-ss[0],Y*np.linalg.norm(land[:,:2]-shore[:,:2],axis=1)[:,None]],-1)
nx=int(np.ceil((ss[-1]-ss[0])/.05));ny=300;xs=ss[0]+(np.arange(nx)+.5)/nx*(ss[-1]-ss[0]);ys=(np.arange(ny)+.5)/ny
S,Y=np.meshgrid(xs,ys);f=RegularGridInterpolator((ss,np.linspace(0,1,31)),v,bounds_error=False,fill_value=None);Wb=f(np.stack([S,Y],-1));W=Wb[..., [0,2,1]]*[1,1,-1]
ids=[j for j,q in enumerate(poses) if q['role']=='train' and ss[0]-28<=cs[j]<=ss[-1]+28]
tex=np.zeros((ny,nx,3),np.float32);mask=np.zeros((ny,nx),np.float32)
@lru_cache(maxsize=10)
def source(j):
 q=poses[j];i=q['id'];assert q['role']=='train';im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-rgb.webp'))).convert('RGB')).astype(np.float32)/255;labels=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))));dd=np.load(io.BytesIO(Z.read(f'depth/{i}.npz')));dh,dw=map(int,dd['shape']);dep=np.full(dh*dw,np.nan,np.float32);dep[dd['index'][dd['agree']>=2]]=dd['depth'][dd['agree']>=2];return q,im,labels,dep.reshape(dh,dw),dh,dw

for l in range(0,nx,100):
 r=min(l+100,nx);cols=[];valids=[];distances=[];W0=W[:,l:r];smed=float(np.mean(xs[l:r]));near=sorted(ids,key=lambda i:abs(cs[i]-smed))[:9]
 for j in near:
  q,im,labels,dep,dh,dw=source(j)
  ray=W0-np.asarray(q['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);local=ray@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-local[...,0],local[...,2]);e=np.arcsin(np.clip(local[...,1],-1,1));uvs=np.stack([theta/(2*np.pi)+.5,.5-e/np.pi],-1);h,w=im.shape[:2];x=uvs[...,0]*w-.5;y=np.clip(uvs[...,1]*h-.5,0,h-1);col=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False) for k in range(3)],-1)
  lh,lw=labels.shape;lx=np.minimum((uvs[...,0]%1)*lw,lw-1).astype(int);ly=np.clip(uvs[...,1]*lh,0,lh-1).astype(int);sem=labels[ly,lx];dx=np.minimum((uvs[...,0]%1)*dw,dw-1).astype(int);dy=np.clip(uvs[...,1]*dh,0,dh-1).astype(int);nearD=dep[dy,dx];occ=np.isfinite(nearD)&(nearD<dist-.7);lum=col.mean(-1);chrom=col.max(-1)-col.min(-1)
  valid=(dist>2.5)&(dist<29)&(ray[...,1]<-.12)&np.isin(sem,(0,1))&(~occ)&(lum>.17)&(lum<.87)&(chrom<.22);cols.append(col);valids.append(valid);distances.append(dist)
 T=np.stack(cols);Q=np.stack(valids);dist=np.stack(distances)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],T,np.nan),axis=0)
 diff=np.mean(abs(T-med),-1);ok=Q&(diff<.055);good=ok.sum(0)>=3;nearest=np.argmin(np.where(ok,dist+30*diff,np.inf),axis=0);best=np.take_along_axis(T,nearest[None,...,None],axis=0)[0];tex[:,l:r]=np.where(good[...,None],best,0);mask[:,l:r]=good
 print('strip',l,r,'supported',int(good.sum()),flush=True)
fallback=np.median(tex[mask>.5],axis=0);tex[mask<.5]=fallback;soft=gaussian_filter(mask,1.3)*mask
Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/'original-corridor-fourth-refined-deck-source-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(np.clip(soft*255,0,255))).save(R/'original-corridor-fourth-refined-deck-source-mask-private.png')
span=np.linalg.norm(land[:,:2]-shore[:,:2],axis=1);area=float(np.sum(mask.mean(0)*np.interp(xs,ss,span))*(ss[-1]-ss[0])/nx)
D.update(seamResidualM=seam,minimumDeckWidthM=float(width.min()),maximumRailShiftM=float(np.max(abs(off))),vertices=v.reshape(-1,3).tolist(),rail=rail.tolist(),shore=shore.tolist(),uv=uv.reshape(-1,2).tolist(),metricUV=metric.reshape(-1,2).tolist(),atlasPixels=[nx,ny],supportedTexels=int(mask.sum()),supportedFraction=float(mask.mean()),supportedAreaM2=area,observedAtlasLengthM=float(ss[-1]-ss[0]),sourceTrainingViewCount=len(ids),limits='Raised deck measured ground planes; river edge uses eight source-triangulated shade centers with inferred vertical mast bases and interpolated rail line. No exact fence bow survey. Adjacent fourth-region atlas masks unobserved locations. All whole-photo reserves excluded.')
(R/'original-corridor-fourth-refined-deck-private.json').write_text(json.dumps(D,separators=(',',':')));print('full refined deck',D['supportedTexels'],D['supportedFraction'],D['supportedAreaM2'],flush=True)
