"""Private training-only hedge front/top appearance atlas, using geometric
projection and semantic low vegetation/terrain agreement, with explicit mask.
Source colors are approximate diffuse evidence at dusk, not reflectance."""
import json,zipfile,io,numpy as np,warnings
from pathlib import Path
from scipy.interpolate import interp1d
from scipy.ndimage import map_coordinates,gaussian_filter
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');H=json.load(open(R/'original-corridor-next-hedge-fit-private.json'));ss=np.asarray(H['stations']);F=np.asarray(H['front']);U=np.asarray(H['outwardLand']);Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C=np.asarray([q['cameraLocalM']for q in P]);st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,[0,2]],axis=0),axis=-1))]
nx=int(np.ceil((ss[-1]-ss[0])/.05));xs=ss[0]+(np.arange(nx)+.5)/nx*(ss[-1]-ss[0]);f=np.stack([np.interp(xs,ss,F[:,k])for k in range(3)],-1);u=np.stack([np.interp(xs,ss,U[:,k])for k in range(2)],-1);u/=np.linalg.norm(u,axis=1)[:,None];u=np.c_[u,np.zeros(len(u))];ids=[j for j,q in enumerate(P)if q['role']=='train' and ss[0]-25<st[j]<ss[-1]+25]
metrics=[]
for part,ny in [('front',30),('top',20)]:
 y=(np.arange(ny)+.5)/ny
 if part=='front':W=f[None,:,:]+np.c_[np.zeros((ny,2)),y[:,None]*H['heightM']][:,None,:]
 else:W=f[None,:,:]+y[:,None,None]*H['widthM']*u[None,:,:]+np.array([0,0,H['heightM']])
 W=W[:,:,[0,2,1]]*[1,1,-1];tex=np.zeros((ny,nx,3),float);mask=np.zeros((ny,nx),bool)
 for l in range(0,nx,120):
  r=min(nx,l+120);cols=[];valids=[];distances=[];W0=W[:,l:r];smed=float(np.mean(xs[l:r]));near=sorted(ids,key=lambda i:abs(st[i]-smed))[:10]
  for j in near:
   q=P[j];i=q['id'];assert q['role']=='train';im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-rgb.webp'))).convert('RGB')).astype(np.float32)/255;sem=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))));dd=np.load(io.BytesIO(Z.read(f'depth/{i}.npz')));dh,dw=map(int,dd['shape']);dep=np.full(dh*dw,np.nan,np.float32);dep[dd['index'][dd['agree']>=2]]=dd['depth'][dd['agree']>=2];dep=dep.reshape(dh,dw);ray=W0-np.asarray(q['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);local=ray@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-local[...,0],local[...,2]);e=np.arcsin(np.clip(local[...,1],-1,1));uv=np.stack([theta/(2*np.pi)+.5,.5-e/np.pi],-1);hh,ww=im.shape[:2];x=uv[...,0]*ww-.5;y0=np.clip(uv[...,1]*hh-.5,0,hh-1);col=np.stack([map_coordinates(im[:,:,k],[y0,x],order=1,mode='wrap',prefilter=False) for k in range(3)],-1);lh,lw=sem.shape;lx=np.minimum((uv[...,0]%1)*lw,lw-1).astype(int);ly=np.clip(uv[...,1]*lh,0,lh-1).astype(int);label=sem[ly,lx];dx=np.minimum((uv[...,0]%1)*dw,dw-1).astype(int);dy=np.clip(uv[...,1]*dh,0,dh-1).astype(int);nearD=dep[dy,dx];occ=np.isfinite(nearD)&(nearD<dist-.9)
   lum=col.mean(-1);green=(col[...,1]>.8*col[...,0])&(col[...,1]>col[...,2]*1.05);valid=(dist>3)&(dist<35)&np.isin(label,(8,9))&(~occ)&(lum>.025)&(lum<.6)&green;cols.append(col);valids.append(valid);distances.append(dist)
  T=np.stack(cols);Q=np.stack(valids);dist=np.stack(distances)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],T,np.nan),axis=0)
  diff=np.mean(abs(T-med),-1);ok=Q&(diff<.07);good=ok.sum(0)>=2;nearest=np.argmin(np.where(ok,dist+30*diff,np.inf),axis=0);best=np.take_along_axis(T,nearest[None,...,None],axis=0)[0];tex[:,l:r]=np.where(good[...,None],best,0);mask[:,l:r]=good
 fallback=np.median(tex[mask],axis=0) if mask.any() else [.13,.16,.06];tex[~mask]=fallback;soft=gaussian_filter(mask.astype(float),.8)*mask
 # For UV increasing height/width, store top-to-bottom flipped into image.
 Image.fromarray(np.uint8(np.clip(tex[::-1]*255,0,255))).save(R/f'original-corridor-next-hedge-{part}-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(np.clip(soft[::-1]*255,0,255))).save(R/f'original-corridor-next-hedge-{part}-mask-private.png')
 metrics.append(dict(part=part,texels=int(mask.sum()),fraction=float(mask.mean()),fallbackRGB=np.asarray(fallback).tolist()));print(metrics[-1],flush=True)
(R/'original-corridor-next-hedge-texture-metrics-private.json').write_text(json.dumps(metrics,indent=2))
