"""Refine original corridor deck outline using triangulated lamp-pier axes
and single-view inferred bows. Bake a full-context source-supported
ground atlas on the corrected physical mesh, preserving holes.
"""
import json,numpy as np,zipfile,io,warnings
from pathlib import Path
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.ndimage import map_coordinates,gaussian_filter
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-next-refined-deck-private.json'));P=json.load(open(R/'original-corridor-pier-triangulation-private.json'));B=json.load(open(R/'original-corridor-bay-fits-private.json'))
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C=np.array([q['cameraLocalM'] for q in poses]);cs=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,[0,2]],axis=0),axis=-1))]
V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));rail=np.array(D['rail']);shore=np.array(D['shore']);land=np.array(D['landedge']);u=shore[:,:2]-rail[:,:2];u/=np.linalg.norm(u,axis=1)[:,None]
# Landward strip is separate from refined original deck. Keep its existing
# native atlas unchanged; use shared edge and fit actual source hedge path.
H=json.load(open(R/'original-corridor-next-hedge-fit-private.json'));front=np.asarray(H['front']);oldland=land.copy();fits=json.load(open(R/'original-corridor-next-landward-plane-corrections-private.json'));corr=np.zeros(len(ss))
for q in fits:
 if q['selected']:
  d=abs(ss-q['station']);w=np.maximum(0,1-d/5.);corr+=w*q['deltaAtOuterEdgeM']
# Smooth transition, no source-unsupported long extrapolation. Exact prior
# seam and old deck edge retained; source fit only changes outer height.
from scipy.ndimage import gaussian_filter1d
corr=gaussian_filter1d(np.clip(corr,-.32,.32),2.);corr[0]=corr[-1]=0;front[:,2]+=corr
v=oldland[:,None,:]+np.linspace(0,1,31)[None,:,None]*(front-oldland)[:,None,:]
S,Y=np.meshgrid(ss,np.linspace(0,1,31),indexing='ij')
uv=np.stack([(S-ss[0])/(ss[-1]-ss[0]),1-Y],-1);metric=np.stack([S-ss[0],Y*np.linalg.norm(front[:,:2]-oldland[:,:2],axis=1)[:,None]],-1)
nx=int(np.ceil((ss[-1]-ss[0])/.05));ny=200;xs=ss[0]+(np.arange(nx)+.5)/nx*(ss[-1]-ss[0]);ys=(np.arange(ny)+.5)/ny
S,Y=np.meshgrid(xs,ys);f=RegularGridInterpolator((ss,np.linspace(0,1,31)),v,bounds_error=False,fill_value=None);Wb=f(np.stack([S,Y],-1));W=Wb[..., [0,2,1]]*[1,1,-1]
ids=[j for j,q in enumerate(poses) if q['role']=='train' and ss[0]-28<=cs[j]<=ss[-1]+28]
tex=np.zeros((ny,nx,3),np.float32);mask=np.zeros((ny,nx),np.float32)
for l in range(0,nx,100):
 r=min(l+100,nx);cols=[];valids=[];distances=[];W0=W[:,l:r];smed=float(np.mean(xs[l:r]));near=sorted(ids,key=lambda i:abs(cs[i]-smed))[:9]
 for j in near:
  q=poses[j];i=q['id'];assert q['role']=='train';im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-rgb.webp'))).convert('RGB')).astype(np.float32)/255;labels=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))));dd=np.load(io.BytesIO(Z.read(f'depth/{i}.npz')));dh,dw=map(int,dd['shape']);dep=np.full(dh*dw,np.nan,np.float32);dep[dd['index'][dd['agree']>=2]]=dd['depth'][dd['agree']>=2];dep=dep.reshape(dh,dw)
  ray=W0-np.asarray(q['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);local=ray@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-local[...,0],local[...,2]);e=np.arcsin(np.clip(local[...,1],-1,1));uvs=np.stack([theta/(2*np.pi)+.5,.5-e/np.pi],-1);h,w=im.shape[:2];x=uvs[...,0]*w-.5;y=np.clip(uvs[...,1]*h-.5,0,h-1);col=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False) for k in range(3)],-1)
  lh,lw=labels.shape;lx=np.minimum((uvs[...,0]%1)*lw,lw-1).astype(int);ly=np.clip(uvs[...,1]*lh,0,lh-1).astype(int);sem=labels[ly,lx];dx=np.minimum((uvs[...,0]%1)*dw,dw-1).astype(int);dy=np.clip(uvs[...,1]*dh,0,dh-1).astype(int);nearD=dep[dy,dx];occ=np.isfinite(nearD)&(nearD<dist-.7);lum=col.mean(-1);chrom=col.max(-1)-col.min(-1)
  valid=(dist>2.5)&(dist<29)&(ray[...,1]<-.12)&np.isin(sem,(0,1))&(~occ)&(lum>.17)&(lum<.87)&(chrom<.22);cols.append(col);valids.append(valid);distances.append(dist)
 T=np.stack(cols);Q=np.stack(valids);dist=np.stack(distances)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],T,np.nan),axis=0)
 diff=np.mean(abs(T-med),-1);ok=Q&(diff<.055);good=ok.sum(0)>=3;nearest=np.argmin(np.where(ok,dist+30*diff,np.inf),axis=0);best=np.take_along_axis(T,nearest[None,...,None],axis=0)[0];tex[:,l:r]=np.where(good[...,None],best,0);mask[:,l:r]=good
 print('strip',l,r,'supported',int(good.sum()),flush=True)
fallback=np.median(tex[mask>.5],axis=0);tex[mask<.5]=fallback;soft=gaussian_filter(mask,1.3)*mask
Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/'original-corridor-next-landward-corrected-source-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(np.clip(soft*255,0,255))).save(R/'original-corridor-next-landward-corrected-source-mask-private.png')
span=np.linalg.norm(front[:,:2]-oldland[:,:2],axis=1);area=float(np.sum(mask.mean(0)*np.interp(xs,ss,span))*(ss[-1]-ss[0])/nx)
D.update(vertices=v.reshape(-1,3).tolist(),landedge=front.tolist(),uv=uv.reshape(-1,2).tolist(),metricUV=metric.reshape(-1,2).tolist(),atlasPixels=[nx,ny],supportedTexels=int(mask.sum()),supportedFraction=float(mask.mean()),supportedAreaM2=area,observedAtlasLengthM=float(ss[-1]-ss[0]),sourceTrainingViewCount=len(ids),limits='Landward pavement extension with six locally retained distinct-training-camera bounded slope improvements, anchor prior deck edge; source atlas infers diffuse ground from training photos only; unobserved holes masked. Not surveyed across entire width.')
(R/'original-corridor-next-landward-corrected-private.json').write_text(json.dumps(D,separators=(',',':')));print('landward corrected extension',D['supportedTexels'],D['supportedFraction'],D['supportedAreaM2'],flush=True)
