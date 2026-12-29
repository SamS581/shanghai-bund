"""Source-only 3D rail-top contrast hypothesis sweep over continuous physical deck.
Candidate positions are projected to intact original panoramas, not evaluated
from a pasted panorama. No source photo is modified. Holdouts separate.
"""
import json,io,zipfile,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
stations=[];rails=[];dirs=[];regions=[]
for reg in ('third','fourth'):
 D=json.loads((R/f'original-corridor-{reg}-refined-deck-private.json').read_text());V=np.asarray(D['rail']);U=np.asarray(D['shore'])-V;U[:,2]=0;U/=np.maximum(np.linalg.norm(U,axis=1,keepdims=True),.001);s=np.linspace(D['stationStart'],D['stationEnd'],len(V));g=np.arange(max(s[0],240.),min(s[-1],302.),.10)
 stations.extend(g.tolist());rails.append(np.stack([np.interp(g,s,V[:,i])for i in range(3)],-1));dirs.append(np.stack([np.interp(g,s,U[:,i])for i in range(3)],-1));regions.extend([reg]*len(g))
S=np.array(stations);V=np.concatenate(rails);U=np.concatenate(dirs);offset=np.arange(-1.2,2.11,.075);heights=np.array([.85,.90,.97,1.04,1.09])
# Prior top lean is 15% of the height, included explicitly.
W=V[:,None,None,:]+U[:,None,None,:]*(offset[None,:,None,None]+.15*heights[None,None,:,None])+np.array([0,0,1.])[None,None,None,:]*heights[None,None,:,None]
shape=W.shape[:3];P=W.reshape(-1,3);poses=json.loads(zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip').read('poses.json'))['poses']
def samples(role):
 native={}
 for f in sorted(Path('restore/native-route').glob('*'+role+'*.zip')):
  z=zipfile.ZipFile(f);m=json.loads(z.read('manifest.json'));assert m['role']==role
  for q in m['images']:assert q['role']==role;native[str(q['id'])]=z
 assert set(native)=={str(q['id']) for q in poses if q['role']==role}
 values=[];rows=[]
 for row,q in enumerate(poses):
  if q['role']!=role:continue
  O=np.asarray(q['cameraLocalM'])@B.T
  if np.min(np.linalg.norm(V[:,:2]-O[:2],axis=1))>20:continue
  d=P-O;dist=np.linalg.norm(d,axis=1);side=((O[None,:]-V)*U).sum(-1);valid=(dist<19)&(dist>1.2)&np.repeat(side<-.5,len(offset)*len(heights))&((O[2]-P[:,2])>.15)
  if not valid.any():continue
  r=(d@B)@np.asarray(q['rotationCameraToWorld']);r/=np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-8);theta=np.arctan2(-r[:,0],r[:,2]);el=np.arcsin(np.clip(r[:,1],-1,1));u=(theta/(2*np.pi)+.5)%1;v=.5-el/np.pi
  image=Image.open(io.BytesIO(native[str(q['id'])].read(str(q['id'])+'.jpg'))).convert('RGB');image.thumbnail((3840,1920));im=np.asarray(image,dtype=np.float32);H,W=im.shape[:2];G=(im@np.array([.2126,.7152,.0722],np.float32))/255.;uv=np.stack([u*W-.5,v*H-.5],-1).reshape(*shape,2).astype(np.float32);Y=map_coordinates(G,[uv[...,1],uv[...,0]],order=1,mode='wrap');Y[~valid.reshape(shape)]=np.nan
  # Center dark stroke vs adjacent samples both above and below. A negative
  # score is evidence against a dark rail; individual occlusions remain possible.
  top=np.nanmedian(Y[:,:,[3,4]],axis=-1);bottom=np.nanmedian(Y[:,:,[0,1]],axis=-1);center=Y[:,:,2];score=np.minimum(top,bottom)-center
  score/=np.maximum(np.maximum(top,bottom),.10);values.append(score);rows.append(row);print(role,row,int(np.isfinite(score).sum()),flush=True)
 return np.array(rows),np.stack(values)
trainRows,T=samples('train');holdRows,H=samples('holdout');valid=np.isfinite(T);count=valid.sum(0);support=((T>.10)&valid).sum(0);score=np.nanmedian(T,axis=0);# preserve positive per-view counts and robust median
np.savez_compressed(R/'original-corridor-middle-continuous-rail-top-sweep-private.npz',station=S,rail=V,outward=U,offsets=offset,regions=np.array(regions),trainRows=trainRows,holdoutRows=holdRows,train=T,holdout=H,median=score,count=count,support=support)
print('train rows',len(trainRows),'heldout rows',len(holdRows),'stations',len(S),'offset hypotheses',len(offset),'samples',int(np.isfinite(T).sum()))
