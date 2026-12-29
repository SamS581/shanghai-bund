"""Aggregate non-identifying training-only garment tone evidence.
Only coarse torso-color histograms from semantic person components; no face,
identity, tracking, individual color/location record or source pixels saved."""
import json,zipfile,io,numpy as np,cv2
from PIL import Image
from scipy.ndimage import label,find_objects
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C=json.load(open(R/'original-corridor-sixth-forward-train-cameras-private.json'));cv2.setNumThreads(1)
colors=[];cnt=0
for q in C:
 row=q['row'];p=P[row];assert q['part']==p['role']=='train';M=np.asarray(q['cameraFrame'],np.float32);W,H=q['resolution'];gx,gy=np.meshgrid(np.arange(W,dtype=np.float32)+.5,np.arange(H,dtype=np.float32)+.5);dr=np.stack([(gx-q['principal'][0])/q['focalPx'],(gy-q['principal'][1])/q['focalPx'],np.ones_like(gx)],-1)@M;dr/=np.linalg.norm(dr,axis=-1,keepdims=True);r=dr@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"train/{p['id']}-labels.png"))));h,w=L.shape;sem=L[np.clip((.5-el/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)]
 im=np.array(Image.open(R/f'original-corridor-sixth-forward-{row}-train-source-private.jpg').convert('RGB'));ids,n=label(sem==11)
 for j,b in enumerate(find_objects(ids)):
  if b is None:continue
  y,x=b;hh=y.stop-y.start;ww=x.stop-x.start
  if not 15< hh <260 or not 5<ww<150 or ww/hh>1.3:continue
  y0=y.start+int(.30*hh);y1=y.start+int(.55*hh);x0=x.start+int(.18*ww);x1=x.start+int(.82*ww);m=ids[y0:y1,x0:x1]==j+1
  rgb=im[y0:y1,x0:x1][m]
  if len(rgb)<10:continue
  # Exclude warm skin-like and very bright specular pixels; only coarse dark/
  # neutral/colored fabric evidence from central torso area.
  a=rgb.astype(float)/255;warm=(a[:,0]>a[:,1]*1.12)&(a[:,1]>a[:,2]*1.10)&(a.mean(1)>.38)&(a.max(1)-a.min(1)<.45);a=a[~warm]
  if len(a)<8:continue
  colors.append(np.median(a,axis=0));cnt+=1
A=np.asarray(colors);print('usable samples',len(A),flush=True);assert len(A)>40;lum=A.mean(1);sat=A.max(1)-A.min(1);r,g,b=A.T
cats=np.full(len(A),0);cats[(lum>.22)&(lum<.50)&(sat<.16)]=1;cats[(lum>=.50)&(sat<.20)]=2;cats[(b-r>.05)&(lum>.11)]=3;cats[(r-b>.09)&(r>g*1.14)&(lum>.15)]=4;cats[(r-b>.045)&(r>=g*.98)&(lum>.27)&(cats!=4)]=5
# Colors are approximate albedo choices based on aggregate bins, not measured
# personal garment colors or source radiometry.
names=['charcoal','slate','ivory','navy','muted rust','warm taupe'];pal=np.array([[.045,.050,.055],[.14,.16,.17],[.57,.55,.49],[.035,.065,.115],[.23,.035,.038],[.28,.21,.15]])
counts=np.bincount(cats,minlength=len(names));out=[dict(name=n,count=int(k),linearColor=c.tolist(),sourceMedian=np.median(A[cats==i],axis=0).tolist()if k else [])for i,(n,k,c) in enumerate(zip(names,counts,pal))]
(R/'original-corridor-anonymous-wardrobe-palette-private.json').write_text(json.dumps(dict(trainingViews=len(C),aggregateTorsoSamples=cnt,bins=out,limits='Coarse aggregate fictional wardrobe palette only; no individual pixels, identity, pose or location retained. Classifier and inferred albedo colors approximate.'),indent=2));print('aggregate wardrobe samples',cnt,'bins',counts.tolist(),flush=True)
