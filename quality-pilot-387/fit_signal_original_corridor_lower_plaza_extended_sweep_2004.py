"""Train-only lower-plaza rough height sweep using source color/ground label
agreement across separated panorama viewpoints. Select only qualified
regions; not proof of actual lower street survey geometry."""
import json,zipfile,io,numpy as np,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');H=json.load(open(R/'original-corridor-hedge-fit-private.json'));F=np.asarray(H['front']);ss=np.asarray(H['stations']);U=np.asarray(H['outwardLand']);Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C=np.asarray([q['cameraLocalM']for q in P]);st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,[0,2]],axis=0),axis=-1))]
from functools import lru_cache
@lru_cache(maxsize=12)
def load(j):
 q=P[j];assert q['role']=='train';i=q['id'];return np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-rgb.webp'))).convert('RGB')).astype(np.float32)/255,np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))))
records=[];ids=[j for j,q in enumerate(P) if q['role']=='train' and ss[0]-15<st[j]<ss[-1]+20]
for s0 in np.arange(ss[0]+5,ss[-1]-4,10):
 xs=np.linspace(s0-4,s0+4,18);ys=np.linspace(2.0,15.0,25);S,Y=np.meshgrid(xs,ys);f=np.stack([np.interp(S,ss,F[:,k])for k in range(3)],-1);u=np.stack([np.interp(S,ss,U[:,k])for k in range(2)],-1);XY=f[...,:2]+u*Y[...,None]
 near=sorted(ids,key=lambda i:abs(st[i]-s0))[:9];results=[]
 for dz in np.arange(-7.2,-1.19,.3):
  W=np.stack([XY[...,0],f[...,2]+dz,-XY[...,1]],-1);cols=[];valids=[]
  for j in near:
   q=P[j];im,sem=load(j);ray=W-np.asarray(q['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);l=ray@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));uv=np.stack([theta/(2*np.pi)+.5,.5-e/np.pi],-1);h,w=im.shape[:2];x=uv[...,0]*w-.5;y=np.clip(uv[...,1]*h-.5,0,h-1);col=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False) for k in range(3)],-1);lh,lw=sem.shape;lx=np.minimum((uv[...,0]%1)*lw,lw-1).astype(int);ly=np.clip(uv[...,1]*lh,0,lh-1).astype(int);labels=sem[ly,lx];lum=col.mean(-1);chrom=col.max(-1)-col.min(-1);valid=(dist>8)&(dist<65)&np.isin(labels,(0,1))&(lum>.15)&(lum<.9)&(chrom<.22);cols.append(col);valids.append(valid)
  T=np.stack(cols);Q=np.stack(valids)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],T,np.nan),axis=0)
  diff=np.mean(abs(T-med),-1);agree=Q&(diff<.07);good=agree.sum(0)>=3;count=int(good.sum());err=float(np.mean(diff[agree&good[None]]))if count else None;score=float(count)*(1-(err or .07)/.07);results.append(dict(heightDeltaM=float(dz),support=count,error=err,score=score))
 results.sort(key=lambda q:-q['score']);r=dict(station=float(s0),best=results[0],runnerUp=results[1],all=results,qualification='Train-only cross-view semantic pavement/color agreement; absolute lower surface height inferred by sweep, not measured depth.')
 records.append(r);print(round(s0,1),results[:3],flush=True)
(R/'original-corridor-lower-plaza-extended-sweep-private.json').write_text(json.dumps(records,indent=2))
