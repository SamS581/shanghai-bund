"""Cross-supported local physical deck appearance, on measured world geometry.
Training photos only; reserved views excluded. Dynamic colors are rejected by
agreement rather than treated as stone geometry. No current materials modified.
"""
import json,numpy as np,zipfile,io
from scipy.ndimage import map_coordinates
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
base=Path('restore/native-route');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];native={}
for f in sorted(base.glob('*train*.zip')):
 z=zipfile.ZipFile(f);m=json.loads(z.read('manifest.json'));assert m['role']=='train'
 for q in m['images']:
  assert q['role']=='train';native[str(q['id'])]=z
assert set(native)=={str(q['id']) for q in poses if q['role']=='train'}
B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);regions=[];stations=[];grids=[]
for name in ('third','fourth'):
 D=json.loads((R/f'original-corridor-{name}-refined-deck-private.json').read_text());V=np.asarray(D['vertices']).reshape(-1,31,3);s=np.linspace(D['stationStart'],D['stationEnd'],len(V));g=np.arange(max(s[0],240.),min(s[-1],294.),.06);p=np.empty((len(g),31,3))
 for i in range(31):
  for j in range(3):p[:,i,j]=np.interp(g,s,V[:,i,j])
 # Normalized deck columns preserve actual physical width, then interpolate across.
 w=np.linspace(0,30,181);q=np.empty((len(g),len(w),3))
 for i in range(len(g)):
  for j in range(3):q[i,:,j]=np.interp(w,np.arange(31),p[i,:,j])
 regions.append(name);stations.extend(g.tolist());grids.append(q)
S=np.array(stations);V=np.concatenate(grids,axis=0);shape=V.shape[:2];P=V.reshape(-1,3);colors=[]
C=[]
for row,q in enumerate(poses):
 if q['role']!='train':continue
 O=np.asarray(q['cameraLocalM'])@B.T
 if np.min(np.linalg.norm(P[::181,:2]-O[:2],axis=1))>23:continue
 d=P-O;dist=np.linalg.norm(d,axis=1);valid=(dist<22)&(dist>1.2)&((O[2]-P[:,2])/np.maximum(dist,1e-6)>.075)
 if not valid.any():continue
 r=(d@B)@np.asarray(q['rotationCameraToWorld']);r/=np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-8);theta=np.arctan2(-r[:,0],r[:,2]);el=np.arcsin(np.clip(r[:,1],-1,1));u=(theta/(2*np.pi)+.5)%1;v=.5-el/np.pi
 image=Image.open(io.BytesIO(native[str(q['id'])].read(str(q['id'])+'.jpg'))).convert("RGB");image.thumbnail((3840,1920));im=np.asarray(image);H,W=im.shape[:2]
 coords=np.stack([u*W-.5,v*H-.5],axis=-1).reshape(*shape,2).astype(np.float32);rgb=np.stack([map_coordinates(im[:,:,i].astype(np.float32),[coords[...,1],coords[...,0]],order=1,mode="wrap") for i in range(3)],axis=-1);rgb[~valid.reshape(shape)]=np.nan;colors.append(rgb);C.append(row)
 print(row,int(valid.sum()),flush=True)
A=np.stack(colors,axis=0);N=np.isfinite(A[...,0]).sum(0)
with np.errstate(all='ignore'):
 med=np.nanmedian(A,axis=0);d=np.nanmean(abs(A-med[None]),axis=-1);cons=np.isfinite(d)&(d<24.);count=cons.sum(0);A[~cons]=np.nan;M=np.nanmedian(A,axis=0)
ok=count>=2;M[~ok]=0;M=np.nan_to_num(M).astype(np.uint8);out=Image.fromarray(M.transpose(1,0,2));out.save(R/'original-corridor-middle-paving-continuous-source-atlas-private.png')
Image.fromarray(np.clip(count.T*40,0,255).astype(np.uint8)).save(R/'original-corridor-middle-paving-continuous-source-support-private.png')
np.savez_compressed(R/'original-corridor-middle-paving-continuous-source-grid-private.npz',station=S,world=V.astype(np.float32),color=M,count=count,visible=N)
rec=dict(trainingRows=len(C),stationSamples=len(S),crossDeckSamples=shape[1],stationLengthM=float(S.max()-S.min()),supportedTexels=int(ok.sum()),threeViewTexels=int((count>=3).sum()),visibleTexels=int((N>0).sum()),crossSupportedFraction=float(ok.mean()),limits='Training-only cross-view color agreement on existing physical deck. Dynamic object/shadow occlusion not guaranteed excluded (consensus is necessary, not sufficient). No selection or actual render yet.')
(R/'original-corridor-middle-paving-continuous-source-audit-private.json').write_text(json.dumps(rec,indent=2));print(rec)
