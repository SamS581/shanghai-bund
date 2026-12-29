"""Direct texture transfer onto the existing geographically mapped 320 m
Magnolia tower's two camera-visible physical facade faces. No geometry
reposition from poorly conditioned distant depth. Use six manually
bounded training views and additional label-gated training panoramas;
independent whole-photo source reserved."""
import json,zipfile,io,numpy as np,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');F=json.load(open(R/'original-corridor-third-magnolia-existing-faces-private.json'));M=json.load(open(R/'original-corridor-third-tall-tower-marks-private.json'));C={q['row']:q for q in json.load(open(R/'original-corridor-third-north-training-cameras-private.json'))}
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];ids=[j for j in range(48,100,2)if P[j]['role']=='train' and j not in M['reserved']];out=[]
for face in (10,11):
 V=np.asarray(F[face]['vertices']);assert V.shape==(4,3);W,H=120,768;u,v=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);pts=(1-v[...,None])*((1-u[...,None])*V[3]+u[...,None]*V[2])+v[...,None]*((1-u[...,None])*V[0]+u[...,None]*V[1]);world=pts[...,[0,2,1]]*[1,1,-1];colors=[];valid=[];distances=[]
 for j in ids:
  q=P[j];id=q['id'];assert q['role']=='train';im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-rgb.webp'))).convert('RGB')).astype(np.float32)/255;lab=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));ray=world-np.asarray(q['cameraLocalM']);ds=np.linalg.norm(ray,axis=-1);ray/=ds[...,None];local=ray@np.asarray(q['rotationCameraToWorld']);U=np.arctan2(-local[...,0],local[...,2])/(2*np.pi)+.5;Y=.5-np.arcsin(np.clip(local[...,1],-1,1))/np.pi;hh,ww=im.shape[:2];x=U*ww-.5;y=np.clip(Y*hh-.5,0,hh-1);col=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False)for k in range(3)],-1);lh,lw=lab.shape;sem=lab[np.clip(Y*lh,0,lh-1).astype(int),np.minimum((U%1)*lw,lw-1).astype(int)];lum=col.mean(-1);ok=(sem==2)&(lum>.025)&(lum<.87)
  if j in M['train']:
   c=C[j];r=(world-np.asarray(c['cameraLocalM']))@np.asarray(c['cameraFrame']).T;uv=np.asarray(c['principal'])+c['focalPx']*r[...,:2]/r[...,2,None];roofL,roofR,band=np.asarray(M['points'][str(j)]);base=np.asarray(M['visible_base_right'][str(j)]);right=np.interp(uv[...,1],[roofR[1],band[1],base[1]],[roofR[0],band[0],base[0]]);left=right-(roofR[0]-roofL[0]);ok&=(uv[...,0]>left-1.5)&(uv[...,0]<right+1.5)&(uv[...,1]>min(roofL[1],roofR[1])-1.2)&(uv[...,1]<base[1]+1.2)
  colors.append(col);valid.append(ok);distances.append(ds)
 T=np.stack(colors);Q=np.stack(valid);dist=np.stack(distances)
 with warnings.catch_warnings():warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],T,np.nan),axis=0)
 d=np.mean(abs(T-med),-1);ok=Q&(d<.09);good=ok.sum(0)>=4;which=np.argmin(np.where(ok,d+dist*.00003,np.inf),axis=0);a=np.take_along_axis(T,which[None,...,None],axis=0)[0];a[~good]=np.median(a[good],axis=0);mask=gaussian_filter(good.astype(np.float32),1.)*good;Image.fromarray(np.uint8(np.clip(a*255,0,255))).save(R/f'original-corridor-third-magnolia-face{face}-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(mask*255)).save(R/f'original-corridor-third-magnolia-face{face}-mask-private.png');out.append(dict(face=face,observedTexels=int(good.sum()),supportedFraction=float(good.mean()),trainingViews=len(ids)))
(R/'original-corridor-third-magnolia-surface-metrics-private.json').write_text(json.dumps(dict(faces=out,limits='Resampled source texture grid on existing mapped tower faces; no new geometry survey or claims of native independent pixel resolution; actual reserve renders required.'),indent=2));print(out)
