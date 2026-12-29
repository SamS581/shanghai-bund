"""Source-correlated visible upper facades for independently qualified long-
baseline solid roof candidate, not an invented full texture or survey."""
import json,numpy as np
from pathlib import Path
from scipy.ndimage import map_coordinates
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-middle-low-context-roof-fit-private.json'));A=json.load(open(R/'original-corridor-middle-low-context-roof-marks-private.json'));C={role:{q['row']:q for q in json.load(open(R/f'original-corridor-middle-low-context-{role}-cameras-private.json'))}for role in ('train','holdout')}
def project(P,c):
 q=(P-np.asarray(c['cameraLocalM']))@np.asarray(c['cameraFrame']).T;return q[...,:2]/q[...,2:3]*c['focalPx']+c['principal']
def sample(role,i,P,normal,center,m):
 c=C[role][i];o=np.asarray(c['cameraLocalM']);to=o-center;to/=np.linalg.norm(to);facing=float(normal@to)
 if facing<.12:return None
 uv=project(P,c);m=np.asarray(m);# strictly interior upper facade, excludes roof/adjacent silhouettes and lower occlusion
 ok=(uv[...,0]>=m[:,0].min()+3)&(uv[...,0]<=m[:,0].max()-3)&(uv[...,1]>=m[:,1].min()+5)&(uv[...,1]<=m[:,1].max()+33)
 im=np.asarray(Image.open(R/f'original-corridor-middle-low-context-{i}-{role}-source-private.jpg')).astype(float)/255.;rgb=np.stack([map_coordinates(im[:,:,j],[uv[...,1]-.5,uv[...,0]-.5],order=1,mode='nearest')for j in range(3)],-1);rgb[~ok]=np.nan;return rgb
result=[]
for q in D:
 if not q['passHeldoutRoof']:continue
 roof=np.asarray(q['roofCornersSourceWorld']);bottom=roof.copy();bottom[:,1]-=63.;center=roof.mean(0);faces=[]
 for j in range(4):
  a,b=roof[j],roof[(j+1)%4];edge=b-a;n=np.cross(edge,[0,-1,0]);n/=np.linalg.norm(n)
  if n@(a-center)<0:n=-n
  W=int(np.ceil(np.linalg.norm(edge)/1.8));H=35;u=(np.arange(W)+.5)/W;t=(np.arange(H)+.5)/H;U,T=np.meshgrid(u,t);P=a[None,None]+U[:,:,None]*edge[None,None]+T[:,:,None]*np.array([0,-63.,0]);frames=[]
  for i,m in A[q['name']]['train'].items():
   r=sample('train',int(i),P,n,center,m)
   if r is not None:frames.append(r)
  if len(frames)<3:continue
  F=np.stack(frames);med=np.nanmedian(F,axis=0);delta=np.nanmean(abs(F-med[None]),axis=-1);support=(delta<.14).sum(0);F[delta>=.14]=np.nan;tex=np.nanmedian(F,axis=0);good=(support>=3)&np.isfinite(tex).all(-1)
  if not good.any():continue
  flat=np.median(tex[good],axis=0);tex[~good]=flat;results=[]
  for i,m in A[q['name']]['holdout'].items():
   rgb=sample('holdout',int(i),P,n,center,m)
   if rgb is None:continue
   valid=good&np.isfinite(rgb).all(-1)
   if valid.sum()<30:continue
   results.append(dict(row=int(i),pixels=int(valid.sum()),flatMAE=float(abs(rgb[valid]-flat).mean()),textureMAE=float(abs(rgb[valid]-tex[valid]).mean())))
  cov=float(good.mean());gate=bool(cov>=.40 and len(results)>=2 and np.mean([v['textureMAE']for v in results])<np.mean([v['flatMAE']for v in results]) and all(v['textureMAE']<=1.06*v['flatMAE']for v in results))
  texname=f'original-corridor-middle-low-context-{q["name"]}-face-{j}-texture-private.png';supportname=texname.replace('texture','support');Image.fromarray(np.round(np.clip(tex,0,1)*255).astype(np.uint8)).save(R/texname);Image.fromarray(np.uint8(good)*255).save(R/supportname)
  rec=dict(face=j,physicalVisibleUpperHeightM=63.,pixels=[W,H],corroboratedTexels=int(good.sum()),coverage=cov,trainingViews=len(frames),heldout=results,medianSourceRGB=flat.tolist(),passHeldoutTexture=gate,texture=texname,support=supportname);faces.append(rec);print(rec,flush=True)
 result.append(dict(name=q['name'],roof=q['roofCornersSourceWorld'],faces=faces,passAnySourceTexture=any(f['passHeldoutTexture']for f in faces),limits='Upper source-visible facade texture only; inferred hidden side/ground closure requires separate native depth and robustness gate. No fabricated lower architecture or exact source building identification.'))
(R/'original-corridor-middle-low-context-texture-prep-private.json').write_text(json.dumps(result,indent=2))
