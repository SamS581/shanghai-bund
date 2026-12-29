"""Native calibrated middle heritage-facing photo crops, separate train/holdout.
Source vegetation semantic mask is used only for aggregate color/shape analysis.
No source people or private photo pixels included in public repository."""
import json,io,zipfile,numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=[json.loads((R/f'original-corridor-{r}-refined-deck-private.json').read_text())for r in ('third','fourth')];V=np.concatenate([np.array(q['vertices']).reshape(-1,31,3)for q in D]);S=np.concatenate([np.linspace(q['stationStart'],q['stationEnd'],len(q['vertices'])//31)for q in D]);tree=cKDTree(V[:,15,:2]);W,H,f=900,600,660.;x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);grid=np.stack([(x-W/2)/f,(y-H/2)/f,np.ones_like(x)],-1)
meta=[]
for role in ('train','holdout'):
 native={}
 for fn in sorted(Path('restore/native-route').glob('*'+role+'*.zip')):
  a=zipfile.ZipFile(fn);m=json.loads(a.read('manifest.json'));assert m['role']==role
  for q in m['images']:assert q['role']==role;native[str(q['id'])]=a
 assert set(native)=={str(q['id'])for q in P if q['role']==role}
 rows=[]
 for row,q in enumerate(P):
  if q['role']!=role:continue
  O=np.asarray(q['cameraLocalM'])@B.T;dist,j=tree.query(O[:2])
  if not 220<S[j]<285 or dist>10:continue
  if role=='train' and row%2:continue
  rows.append((row,j))
 sheet=Image.new('RGB',(900,320*((len(rows)+1)//2)),'#222');draw=ImageDraw.Draw(sheet)
 for k,(row,j)in enumerate(rows):
  q=P[row];O=np.asarray(q['cameraLocalM'])@B.T;v=V[j,-1]-V[j,15];v[2]=0;v/=np.linalg.norm(v);h=v@B;h[1]=-.05;h/=np.linalg.norm(h);right=np.cross(h,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(h,right);A=np.stack([right,down,h]);r=grid@A;r/=np.linalg.norm(r,axis=-1,keepdims=True);r=r@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));u=(theta/(2*np.pi)+.5)%1;t=.5-el/np.pi;id=str(q['id'])
  im=Image.open(io.BytesIO(native[id].read(id+'.jpg'))).convert('RGB');im.thumbnail((3840,1920));I=np.array(im);hh,ww=I.shape[:2];rgb=np.stack([map_coordinates(I[:,:,i],[(t*hh-.5),(u*ww-.5)],order=1,mode='wrap')for i in range(3)],-1).astype('uint8')
  L=np.array(Image.open(io.BytesIO(Z.read(role+'/'+id+'-labels.png'))));lh,lw=L.shape;label=L[np.minimum((t*lh).astype(int),lh-1),np.minimum((u*lw).astype(int),lw-1)]
  mask=label==8;g=rgb@np.array([.2126,.7152,.0722]);med=np.median(rgb[mask],axis=0)if mask.any()else [0]*3;meta.append(dict(row=row,role=role,station=float(S[j]),cameraLocalM=q['cameraLocalM'],cameraFrame=A.tolist(),focalPx=f,principal=[W/2,H/2],resolution=[W,H],vegetationPixels=int(mask.sum()),vegetationMedianRGB=np.asarray(med).tolist(),vegetationLumaQuantiles=np.quantile(g[mask],[.1,.25,.5,.75,.9]).tolist()if mask.any()else []))
  Image.fromarray(rgb).save(R/f'original-corridor-middle-west-canopy-{row}-{role}-source-private.jpg',quality=95);Image.fromarray(label).save(R/f'original-corridor-middle-west-canopy-{row}-{role}-labels-private.png')
  x0=k%2*450;y0=k//2*320;sheet.paste(Image.fromarray(rgb).resize((450,300)),(x0,y0+18));draw.text((x0+4,y0+2),f'{role} {row}',fill='white')
 sheet.save(R/f'original-corridor-middle-west-canopy-{role}-sheet-private.jpg',quality=90)
(R/'original-corridor-middle-west-canopy-cameras-private.json').write_text(json.dumps(meta,indent=2));print([(q['row'],q['role'],q['vegetationPixels'],q['vegetationMedianRGB'])for q in meta])
