"""Frozen calibrated source silhouette extraction, training and withheld saved separately."""
import json,numpy as np,zipfile,io
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import maximum_filter,uniform_filter,median_filter,binary_opening
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses']
for role in ('train','holdout'):
 C=json.load((R/f'original-corridor-middle-low-context-{role}-cameras-private.json').open());out=[]
 for q in C:
  row=q['row'];assert poses[row]['role']==role and q['part']==role
  im=np.array(Image.open(R/f'original-corridor-middle-low-context-{row}-{role}-source-private.jpg').convert('RGB'))
  H,W=im.shape[:2];gx,gy=np.meshgrid(np.arange(W,dtype=np.float32)+.5,np.arange(H,dtype=np.float32)+.5)
  A=np.asarray(q['cameraFrame'],np.float32);r=np.stack([(gx-q['principal'][0])/q['focalPx'],(gy-q['principal'][1])/q['focalPx'],np.ones_like(gx)],-1)@A;r/=np.linalg.norm(r,axis=-1,keepdims=True)
  l=r@np.asarray(poses[row]['rotationCameraToWorld'],np.float32);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1))
  L=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{poses[row]["id"]}-labels.png'))));lh,lw=L.shape
  lab=L[np.clip((.5-e/np.pi)*lh,0,lh-1).astype(int),(((theta/(2*np.pi)+.5)%1)*lw).astype(int)]
  X=(gx-W/2)/W;Y=(gy-H/2)/H;design=np.stack([np.ones_like(X),X,Y,X*X,Y*Y,X*Y],-1).astype(np.float32)
  m=(lab==10)&(gy<400);x0=design[m][::8];rgb=im[m][::8].astype(np.float32)/255
  beta=np.linalg.lstsq(x0,rgb,rcond=None)[0];err=np.mean(abs(x0@beta-rgb),axis=1);ok=err<.045;beta=np.linalg.lstsq(x0[ok],rgb[ok],rcond=None)[0]
  nonsky=np.mean(abs(im.astype(np.float32)/255-design@beta),-1)>.055
  building=maximum_filter((lab==2)|(lab==6),size=9)&nonsky&(gy>=55)&(gy<550)
  building&=~((im[:,:,0]>235)&(im[:,:,1]>210)&(im[:,:,2]<205))
  # Keep connected sky-silhouette surface pixels, ignore isolated lamp glare/protrusions.
  building &= uniform_filter(building.astype(np.float32),size=3)>.60
  boundary=np.full(W,np.nan)
  for x in range(W):
   ys=np.flatnonzero(building[:,x])
   if len(ys):boundary[x]=float(ys.min()+.5)
  # Fixed width-3 median only where all neighboring columns supported.
  smooth=boundary.copy()
  for x in range(1,W-1):
   v=boundary[x-1:x+2]
   if np.isfinite(v).all():smooth[x]=np.median(v)
  out.append(dict(row=row,role=role,skyFitInlierFraction=float(ok.mean()),boundary=[None if not np.isfinite(y) else float(y) for y in smooth]))
  print(role,row,'boundary columns',np.isfinite(smooth).sum(),flush=True)
  if row in (80,15,79,143):
   I=Image.fromarray(im);draw=ImageDraw.Draw(I)
   for x in range(W):
    if np.isfinite(smooth[x]):draw.point((x,int(smooth[x])),fill=(20,255,60))
   I.crop((0,55,min(W,1300),550)).save(P/f'wide-left-skyline-boundary-{row}-{role}-private.png')
 (P/f'wide-left-skyline-boundaries-{role}-private.json').write_text(json.dumps(out,separators=(',',':')))
