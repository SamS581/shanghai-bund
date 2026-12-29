"""Rectify independent native source river appearance into an approximate
physical datum and measure metric texture spectrum. Water is dynamic: only
statistical wavelengths/anisotropy and color contrast are measured; wave
height, speed, phase and normals are NOT recovered.
"""
import json,io,zipfile,numpy as np
from pathlib import Path
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=[json.loads((R/f'original-corridor-{r}-refined-deck-private.json').read_text())for r in ('third','fourth')];rail=np.concatenate([np.asarray(q['rail'])for q in D]);shore=np.concatenate([np.asarray(q['shore'])for q in D]);S=np.concatenate([np.linspace(q['stationStart'],q['stationEnd'],len(q['rail']))for q in D]);U=shore-rail;U[:,2]=0;U/=np.linalg.norm(U,axis=1,keepdims=True);tree=cKDTree(rail[:,:2]);step=.025;W,H=240,160;x,y=np.meshgrid((np.arange(W)-(W-1)/2)*step,(np.arange(H)-(H-1)/2)*step);datum=-3.45
meta=[];patches={}
for role in ('train','holdout'):
 native={}
 for fn in sorted(Path('restore/native-route').glob('*'+role+'*.zip')):
  z=zipfile.ZipFile(fn);m=json.loads(z.read('manifest.json'));assert m['role']==role
  for a in m['images']:assert a['role']==role;native[str(a['id'])]=z
 assert set(native)=={str(q['id'])for q in P if q['role']==role};k=0;images=[]
 for row,q in enumerate(P):
  if q['role']!=role:continue
  O=np.asarray(q['cameraLocalM'])@B.T;_,j=tree.query(O[:2])
  if not 225<S[j]<290:continue
  if role=='train' and row%2:continue
  u=U[j];along=np.array([-u[1],u[0],0]);base=shore[j].copy();base[2]=datum;id=str(q['id']);im=np.array(Image.open(io.BytesIO(native[id].read(id+'.jpg'))).convert('RGB'));hh,ww=im.shape[:2]
  for distance in (8.,15.):
   # Tangential x, perpendicular y; only a statistical assumed plane, not surveyed tide.
   G=base[None,None]+distance*u+x[:,:,None]*along+y[:,:,None]*u;d=G-O;r=(d@B)@np.asarray(q['rotationCameraToWorld']);r/=np.linalg.norm(r,axis=-1,keepdims=True);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));su=(theta/(2*np.pi)+.5)%1;sv=.5-el/np.pi;rgb=np.stack([map_coordinates(im[:,:,i],[(sv*hh-.5),(su*ww-.5)],order=1,mode='wrap')for i in range(3)],-1).astype('uint8')
   key=f'{role}-{row}-{int(distance)}';patches[key]=rgb;images.append((key,rgb));meta.append(dict(key=key,row=row,role=role,assumedPlaneZ=datum,patchWidthM=W*step,patchDepthM=H*step,metricPixelM=step,outwardOffsetM=distance,axisAlong=along.tolist(),axisOutward=u.tolist()))
  print(role,row,flush=True)
 sheet=Image.new('RGB',(960,180*((len(images)+3)//4)),'#222');dr=ImageDraw.Draw(sheet)
 for i,(n,rgb)in enumerate(images):
  x0=i%4*240;y0=i//4*180;sheet.paste(Image.fromarray(rgb),(x0,y0+18));dr.text((x0+4,y0+2),n,fill='white')
 sheet.save(R/f'original-corridor-middle-water-metric-{role}-sheet-private.jpg',quality=93)
np.savez_compressed(R/'original-corridor-middle-water-metric-patches-private.npz',**patches);(R/'original-corridor-middle-water-metric-patch-cameras-private.json').write_text(json.dumps(meta,indent=2));print('patches',len(meta))
