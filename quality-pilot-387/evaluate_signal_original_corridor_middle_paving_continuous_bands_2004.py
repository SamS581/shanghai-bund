"""Evaluate locked training stone-band geometry on whole reserved panoramas.
Source contrast measured in adjacent strips at identical cross-deck positions.
No reserved data enters physical fit or material contrast estimate.
"""
import io,json,zipfile,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=np.load(R/'original-corridor-middle-paving-continuous-source-grid-private.npz');V=Z['world'];S=Z['station'];shape=V.shape[:2];P=V.reshape(-1,3);A=json.loads((R/'original-corridor-middle-paving-continuous-band-fit-private.json').read_text());B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);poses=json.loads(zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip').read('poses.json'))['poses'];native={}
for f in sorted(Path('restore/native-route').glob('*holdout*.zip')):
 z=zipfile.ZipFile(f);m=json.loads(z.read('manifest.json'));assert m['role']=='holdout'
 for q in m['images']:assert q['role']=='holdout';native[str(q['id'])]=z
assert set(native)=={str(q['id']) for q in poses if q['role']=='holdout'}
masks=[]
for q in A['selected']:
 n=np.asarray(q['normal']);lo,hi=sorted(q['edgeOffsets']);v=V[:,:,:2]@n;r=(hi-lo);i=np.array(q['sourceEdgeSamples']);a,b=max(0,i[:,1].min()-35),min(len(S),i[:,2].max()+36);scope=np.zeros(shape,bool);scope[a:b,34:170]=True
 inside=scope&(v>lo+.18*r)&(v<hi-.18*r);outside=scope&(((v>lo-.65)&(v<lo-.22))|((v>hi+.22)&(v<hi+.65)))
 masks.append((q['index'],inside,outside))
out={q['index']:[] for q in A['selected']}
for row,q in enumerate(poses):
 if q['role']!='holdout':continue
 O=np.asarray(q['cameraLocalM'])@B.T
 if np.min(np.linalg.norm(P[::181,:2]-O[:2],axis=1))>23:continue
 d=P-O;dist=np.linalg.norm(d,axis=1);valid=(dist<20)&(dist>1.2)&((O[2]-P[:,2])/np.maximum(dist,1e-6)>.09)
 if not valid.any():continue
 r=(d@B)@np.asarray(q['rotationCameraToWorld']);r/=np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-8);theta=np.arctan2(-r[:,0],r[:,2]);el=np.arcsin(np.clip(r[:,1],-1,1));u=(theta/(2*np.pi)+.5)%1;v=.5-el/np.pi
 image=Image.open(io.BytesIO(native[str(q['id'])].read(str(q['id'])+'.jpg'))).convert('RGB');image.thumbnail((3840,1920));im=np.asarray(image,dtype=np.float32);H,W=im.shape[:2];G=im@np.array([.2126,.7152,.0722],np.float32);coord=np.stack([u*W-.5,v*H-.5],-1).reshape(*shape,2).astype(np.float32);Y=map_coordinates(G,[coord[...,1],coord[...,0]],order=1,mode='wrap');Y[~valid.reshape(shape)]=np.nan
 for idx,inside,outside in masks:
  ri=[]
  for y in range(34,170,2):
   a=Y[inside[:,y],y];b=Y[outside[:,y],y];a=a[np.isfinite(a)];b=b[np.isfinite(b)]
   if len(a)>=4 and len(b)>=5 and np.median(b)>30:ri.append(float(np.median(a)/np.median(b)))
  if len(ri)>=15:out[idx].append(dict(wholePhotoRow=row,crossDeckComparisons=len(ri),medianSRGBLuminanceRatio=float(np.median(ri))))
result=[]
for k,v in out.items():
 ratios=[q['medianSRGBLuminanceRatio'] for q in v];wins=sum(z<.86 for z in ratios);result.append(dict(index=k,eligibleWholePhotos=len(v),darkerPhotos=wins,medianHeldoutRatio=float(np.median(ratios))if v else None,qualified=len(v)>=2 and wins>=2 and wins>=.6*len(v),photos=v));print(k,len(v),wins,round(float(np.median(ratios)),3)if v else None)
(R/'original-corridor-middle-paving-continuous-band-heldout-private.json').write_text(json.dumps(dict(bands=result,limits='Independent whole-photo source contrast only; not rendered image error. No refit.'),indent=2))
