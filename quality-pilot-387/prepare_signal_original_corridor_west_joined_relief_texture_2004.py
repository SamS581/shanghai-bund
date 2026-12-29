"""Bake training-only native photographic material on the strongest actual
triangulated vertical facade plane. Mask source disagreement/occlusion;
material is approximate dusk color, not light-independent reflectance.
The plane is measured-supported but between landmarks is inferred."""
import json,zipfile,io,numpy as np,warnings
from pathlib import Path
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.interpolate import RegularGridInterpolator
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=json.load(open(R/'original-corridor-west-joined-relief-plane-private.json'));Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C=np.asarray([q['cameraLocalM']for q in poses]);st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,[0,2]],axis=0),axis=-1))];Cb=C[:,[0,2,1]]*[1,-1,1]
o=np.asarray(P['center']);t=np.asarray(P['tangent']);lo,hi=P['along'];z0,z1=P['height'];nx=int(np.ceil((hi-lo)/.065));ny=int(np.ceil((z1-z0)/.065));xs=lo+(np.arange(nx)+.5)/nx*(hi-lo);ys=z0+(np.arange(ny)+.5)/ny*(z1-z0);S,Y=np.meshgrid(xs,ys);G=np.load(R/'original-corridor-west-joined-relief-private.npz');offset=RegularGridInterpolator((G['z'],G['x']),G['offset'],bounds_error=False,fill_value=0.)(np.stack([Y,S],-1));XY=o+S[...,None]*t+offset[...,None]*np.asarray(P['normal']);W=np.stack([XY[...,0],Y,-XY[...,1]],-1)
ids=[j for j,q in enumerate(poses)if q['role']=='train' and st[j]<285];tex=np.zeros((ny,nx,3),float);mask=np.zeros((ny,nx),bool)
for l in range(0,nx,100):
 r=min(nx,l+100);W0=W[:,l:r];coords=XY[:,l:r].mean((0,1));near=sorted(ids,key=lambda i:np.linalg.norm(Cb[i,:2]-coords))[:9]
 cols=[];valids=[];distances=[]
 for j in near:
  q=poses[j];i=q['id'];assert q['role']=='train';im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-rgb.webp'))).convert('RGB')).astype(np.float32)/255;sem=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))));dd=np.load(io.BytesIO(Z.read(f'depth/{i}.npz')));dh,dw=map(int,dd['shape']);dep=np.full(dh*dw,np.nan,np.float32);dep[dd['index'][dd['agree']>=2]]=dd['depth'][dd['agree']>=2];dep=dep.reshape(dh,dw);ray=W0-np.asarray(q['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);local=ray@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-local[...,0],local[...,2]);e=np.arcsin(np.clip(local[...,1],-1,1));uv=np.stack([theta/(2*np.pi)+.5,.5-e/np.pi],-1);hh,ww=im.shape[:2];x=uv[...,0]*ww-.5;y=np.clip(uv[...,1]*hh-.5,0,hh-1);col=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False) for k in range(3)],-1)
  lh,lw=sem.shape;lx=np.minimum((uv[...,0]%1)*lw,lw-1).astype(int);ly=np.clip(uv[...,1]*lh,0,lh-1).astype(int);label=sem[ly,lx];dx=np.minimum((uv[...,0]%1)*dw,dw-1).astype(int);dy=np.clip(uv[...,1]*dh,0,dh-1).astype(int);nearD=dep[dy,dx];occ=np.isfinite(nearD)&(nearD<dist-2.0);normal=np.abs(ray[...,0]*P['normal'][0]-ray[...,2]*P['normal'][1]);valid=(dist>15)&(dist<125)&np.isin(label,(2,3))&(~occ)&(normal>.35);cols.append(col);valids.append(valid);distances.append(dist)
 T=np.stack(cols);Q=np.stack(valids);dist=np.stack(distances)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],T,np.nan),axis=0)
 diff=np.mean(abs(T-med),-1);ok=Q&(diff<.07);good=ok.sum(0)>=3;nearest=np.argmin(np.where(ok,dist+42*diff,np.inf),axis=0);best=np.take_along_axis(T,nearest[None,...,None],axis=0)[0];tex[:,l:r]=np.where(good[...,None],best,0);mask[:,l:r]=good;print('strip',l,r,int(good.sum()),flush=True)
fallback=np.median(tex[mask],axis=0);tex[~mask]=fallback;soft=gaussian_filter(mask.astype(float),.8)*mask
# UV increases height, flip for image scanline order.
Image.fromarray(np.uint8(np.clip(tex[::-1]*255,0,255))).save(R/'original-corridor-west-joined-relief-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(np.clip(soft[::-1]*255,0,255))).save(R/'original-corridor-west-joined-relief-mask-private.png')
P.update(atlasPixels=[nx,ny],supportedTexels=int(mask.sum()),supportedFraction=float(mask.mean()),supportedAreaM2=float(mask.mean()*(hi-lo)*(z1-z0)),limits='Physical bounded relief mesh fitted from deduplicated source-supported architectural landmarks near the main plane; inferred interpolation between supported samples. Source material with 3-view color and semantic agreement and explicit mask. Not a complete building scan.')
(R/'original-corridor-west-joined-relief-textured-private.json').write_text(json.dumps(P,indent=2));print({k:v for k,v in P.items()if k not in ('center','tangent','normal','along','height')},flush=True)
