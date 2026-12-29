"""Project actual static stone seating front surface appearance from training views.
Two independent sources must agree in color and not be occluded by depth.
"""
import json,numpy as np,zipfile,io,warnings
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates,gaussian_filter
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=json.load(open(R/'original-corridor-third-shrub-seating-fit-private.json'))
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C=np.array([q['cameraLocalM'] for q in poses]);cs=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,[0,2]],axis=0),axis=-1))]
ss=np.asarray(D['stations']);front=np.asarray(D['front']);h=np.asarray(D['height']);v=front[:,None,:]+(1-np.linspace(0,1,31))[None,:,None]*h[:,None,None]*np.array([0,0,1])
nx=int(np.ceil((ss[-1]-ss[0])/.020));ny=64;xs=ss[0]+(np.arange(nx)+.5)/nx*(ss[-1]-ss[0]);ys=(np.arange(ny)+.5)/ny
S,Y=np.meshgrid(xs,ys);f=RegularGridInterpolator((ss,np.linspace(0,1,31)),v,bounds_error=False,fill_value=None);Wb=f(np.stack([S,Y],-1));W=Wb[..., [0,2,1]]*[1,1,-1]
ids=[j for j,q in enumerate(poses) if q['role']=='train' and ss[0]-28<=cs[j]<=ss[-1]+28]
tex=np.zeros((ny,nx,3),np.float32);mask=np.zeros((ny,nx),np.float32)
for l in range(0,nx,100):
 r=min(l+100,nx);cols=[];valids=[];distances=[];W0=W[:,l:r];smed=float(np.mean(xs[l:r]));near=sorted(ids,key=lambda i:abs(cs[i]-smed))[:9]
 for j in near:
  q=poses[j];i=q['id'];assert q['role']=='train';im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-rgb.webp'))).convert('RGB')).astype(np.float32)/255;labels=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))));dd=np.load(io.BytesIO(Z.read(f'depth/{i}.npz')));dh,dw=map(int,dd['shape']);dep=np.full(dh*dw,np.nan,np.float32);dep[dd['index'][dd['agree']>=2]]=dd['depth'][dd['agree']>=2];dep=dep.reshape(dh,dw)
  ray=W0-np.asarray(q['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);local=ray@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-local[...,0],local[...,2]);e=np.arcsin(np.clip(local[...,1],-1,1));uvs=np.stack([theta/(2*np.pi)+.5,.5-e/np.pi],-1);h,w=im.shape[:2];x=uvs[...,0]*w-.5;y=np.clip(uvs[...,1]*h-.5,0,h-1);col=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False) for k in range(3)],-1)
  lh,lw=labels.shape;lx=np.minimum((uvs[...,0]%1)*lw,lw-1).astype(int);ly=np.clip(uvs[...,1]*lh,0,lh-1).astype(int);sem=labels[ly,lx];dx=np.minimum((uvs[...,0]%1)*dw,dw-1).astype(int);dy=np.clip(uvs[...,1]*dh,0,dh-1).astype(int);nearD=dep[dy,dx];occ=np.isfinite(nearD)&(nearD<dist-.7);lum=col.mean(-1);chrom=col.max(-1)-col.min(-1)
  valid=(dist>2.5)&(dist<29)&np.isin(sem,(2,3,4))&(~occ)&(lum>.08)&(lum<.85)&(chrom<.25);cols.append(col);valids.append(valid);distances.append(dist)
 T=np.stack(cols);Q=np.stack(valids);dist=np.stack(distances)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],T,np.nan),axis=0)
 diff=np.mean(abs(T-med),-1);ok=Q&(diff<.08);good=ok.sum(0)>=2;nearest=np.argmin(np.where(ok,dist+30*diff,np.inf),axis=0);best=np.take_along_axis(T,nearest[None,...,None],axis=0)[0];tex[:,l:r]=np.where(good[...,None],best,0);mask[:,l:r]=good
 print('strip',l,r,'supported',int(good.sum()),flush=True)
assert mask.sum()>100;fallback=np.median(tex[mask>.5],axis=0);tex[mask<.5]=fallback;soft=gaussian_filter(mask,1.3)*mask
Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/'original-corridor-third-shrub-seating-source-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(np.clip(soft*255,0,255))).save(R/'original-corridor-third-shrub-seating-source-mask-private.png')

(R/'original-corridor-third-shrub-seating-atlas-metrics-private.json').write_text(json.dumps(dict(observedTexels=int(mask.sum()),totalTexels=mask.size,coverage=float(mask.mean()),fallbackRGB=fallback.tolist(),sources=len(ids),limits='Low seating front texture gated by at least two training views; unobserved material inferred.'),indent=2))
print('wall supported',int(mask.sum()),float(mask.mean()))
