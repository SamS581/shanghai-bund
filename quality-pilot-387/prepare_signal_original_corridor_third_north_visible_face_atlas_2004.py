"""Create training-only photo transfer atlas for existing mapped north faces.
Require cross-view agreement and reject unsupported UV texels. No selection
until actual held-out render is compared; texture cannot repair geometry."""
import json,zipfile,io,numpy as np,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');F=json.load(open(R/'original-corridor-third-north-visible-faces-private.json'));C={q['row']:q for q in json.load(open(R/'original-corridor-third-north-training-cameras-private.json'))}
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];out=[]
# Reuse nearby training panoramic pixels, no withheld files.
images={}
for j,c in C.items():
 p=P[j];assert p['role']=='train';id=p['id'];images[j]=(np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-rgb.webp'))).convert('RGB'),dtype=np.float32)/255,np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png')))))
for idx,f in enumerate(F[:45]):
 if f['trainingViews']<3 or not f.get('material'):continue
 V=np.asarray(f['vertices']);edgeW=(np.linalg.norm(V[1]-V[0])+np.linalg.norm(V[2]-V[3]))*.5;edgeH=(np.linalg.norm(V[3]-V[0])+np.linalg.norm(V[2]-V[1]))*.5
 if min(edgeW,edgeH)<3:continue
 W=int(np.clip(edgeW*6,72,768));H=int(np.clip(edgeH*6,72,768));u,v=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);pts=(1-v[...,None])*((1-u[...,None])*V[3]+u[...,None]*V[2])+v[...,None]*((1-u[...,None])*V[0]+u[...,None]*V[1]);world=pts[...,[0,2,1]]*[1,1,-1];colors=[];valid=[];distance=[]
 for j,c in C.items():
  if int(f['byTrainingRow'].get(str(j),0))<2:continue
  p=P[j];im,L=images[j];ray=world-np.asarray(p['cameraLocalM']);ds=np.linalg.norm(ray,axis=-1);ray/=ds[...,None];local=ray@np.asarray(p['rotationCameraToWorld']);U=np.arctan2(-local[...,0],local[...,2])/(2*np.pi)+.5;Y=.5-np.arcsin(np.clip(local[...,1],-1,1))/np.pi;hh,ww=im.shape[:2];x=U*ww-.5;y=np.clip(Y*hh-.5,0,hh-1);col=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False)for k in range(3)],-1);lh,lw=L.shape;sem=L[np.clip(Y*lh,0,lh-1).astype(int),np.minimum((U%1)*lw,lw-1).astype(int)];v0=(world-np.asarray(c['cameraLocalM']))@np.asarray(c['cameraFrame']).T;proj=np.asarray(c['principal'])+c['focalPx']*v0[...,:2]/v0[...,2,None];lum=col.mean(-1);ok=np.isin(sem,(2,3))&(lum>.025)&(lum<.95)&(v0[...,2]>1)&(proj[...,0]>=0)&(proj[...,0]<c['resolution'][0])&(proj[...,1]>=0)&(proj[...,1]<c['resolution'][1])
  colors.append(col);valid.append(ok);distance.append(ds)
 if len(colors)<3:continue
 T=np.stack(colors);Q=np.stack(valid);dist=np.stack(distance)
 with warnings.catch_warnings():warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],T,np.nan),axis=0)
 d=np.mean(abs(T-med),-1);ok=Q&(d<.075);good=ok.sum(0)>=3
 if good.sum()<400 or good.mean()<.10:continue
 which=np.argmin(np.where(ok,d+dist*.0001,np.inf),axis=0);a=np.take_along_axis(T,which[None,...,None],axis=0)[0];a[~good]=np.median(a[good],axis=0);mask=gaussian_filter(good.astype(np.float32),1.)*good
 Image.fromarray(np.uint8(np.clip(a*255,0,255))).save(R/f'original-corridor-third-north-visible-face-{idx}-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(mask*255)).save(R/f'original-corridor-third-north-visible-face-{idx}-mask-private.png');out.append(dict(index=idx,object=f['object'],face=f['face'],texels=int(good.sum()),supportedFraction=float(good.mean()),views=len(colors),approxAreaM2=float(f['areaM2']*good.mean())))
(R/'original-corridor-third-north-visible-face-atlas-metrics-private.json').write_text(json.dumps(out,indent=2));print('accepted candidate face atlases',len(out),'texels',sum(q['texels']for q in out),'supported area',sum(q['approxAreaM2']for q in out))
