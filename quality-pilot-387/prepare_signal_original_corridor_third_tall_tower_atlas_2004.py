"""Project source-training photographs onto the vertically constrained far
tower front. The 3D plane is approximate; select compatible observations
where at least three agree, reject foreground semantic conflicts. This is
not a full surveyed tower and no name or base dimensions are asserted."""
import json,zipfile,io,numpy as np,warnings
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-third-tall-tower-fit-private.json'));M=json.load(open(R/'original-corridor-third-tall-tower-marks-private.json'));P=np.asarray(D['verticalFit']['landmarks']);z0=D['visibleLowerFacade']['heightM'];z1=np.mean(P[:2,2]);W,H=128,720;u,v=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H)
pts=P[0]+u[...,None]*(P[1]-P[0]);pts[...,2]=z1-v*(z1-z0);world=pts[...,[0,2,1]]*[1,1,-1]
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];cols=[];valids=[];ds=[]
for j in M['train']:
 q=poses[j];assert q['role']=='train';id=q['id'];im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-rgb.webp'))).convert('RGB')).astype(np.float32)/255;labels=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));ray=world-np.asarray(q['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);r=ray@np.asarray(q['rotationCameraToWorld']);U=np.arctan2(-r[...,0],r[...,2])/(2*np.pi)+.5;V=.5-np.arcsin(np.clip(r[...,1],-1,1))/np.pi;hh,ww=im.shape[:2];x=U*ww-.5;y=np.clip(V*hh-.5,0,hh-1);col=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False)for k in range(3)],-1);lh,lw=labels.shape;sem=labels[np.clip(V*lh,0,lh-1).astype(int),np.minimum((U%1)*lw,lw-1).astype(int)];lum=col.mean(-1);ok=(sem==2)&(lum>.022)&(lum<.85);cols.append(col);valids.append(ok);ds.append(dist)
T=np.stack(cols);Q=np.stack(valids);dist=np.stack(ds)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],T,np.nan),axis=0)
diff=np.mean(abs(T-med),-1);ok=Q&(diff<.10);good=ok.sum(0)>=3;best=np.argmin(np.where(ok,diff+dist*.000035,np.inf),axis=0);a=np.take_along_axis(T,best[None,...,None],axis=0)[0];fallback=np.median(a[good],axis=0);a[~good]=fallback;a=gaussian_filter(a,(.45,.45,0));Image.fromarray(np.uint8(np.clip(a*255,0,255))).save(R/'original-corridor-third-tall-tower-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(good*255)).save(R/'original-corridor-third-tall-tower-mask-private.png')
out=dict(observedTexels=int(good.sum()),totalTexels=int(good.size),coverage=float(good.mean()),sources=len(M['train']),limits='Supersampled texture grid does not equal independent raw image resolution. Far plane registration is approximate; existing mapped geometry must be inspected before replacement.')
(R/'original-corridor-third-tall-tower-atlas-metrics-private.json').write_text(json.dumps(out,indent=2));print(out)
