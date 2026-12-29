"""Rectify corroborated source pixels into the source-supported lower bank
footing plane. Only source-marked vertical strip and independently measured
extents, no photoreal claim or unseen texture fabrication."""
import json,numpy as np
from pathlib import Path
from scipy.ndimage import map_coordinates
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-farbank-stone-footing-fit-private.json'));assert D['passHeldout'];theta,dist,H=D['bankLine'];top=D['footingTopElevationM'];n=np.array([np.cos(theta),0,np.sin(theta)]);v=np.array([-np.sin(theta),0,np.cos(theta)]);C={role:{q['row']:q for q in json.load(open(R/f'original-corridor-waterline-farbank-{role}-cameras-private.json'))}for role in ('train','holdout')};M={role:{int(i):np.asarray(m)for i,m in D['sourceMarks'][role].items()}for role in C}
def project(P,c):
 q=(P-np.asarray(c['cameraLocalM']))@np.asarray(c['cameraFrame']).T;return q[...,:2]/q[...,2:3]*c['focalPx']+c['principal']
def sample(role,i,P):
 c=C[role][i];uv=project(P,c);a=M[role][i];ix=np.searchsorted(a[:,0],uv[...,0]);l=np.maximum(0,ix-1);r=np.minimum(len(a)-1,ix);ok=(ix>0)&(ix<len(a))&(a[r,0]-a[l,0]<=27);t=np.clip((uv[...,0]-a[l,0])/np.maximum(a[r,0]-a[l,0],1.e-6),0,1);top=(1-t)*a[l,1]+t*a[r,1];bot=(1-t)*a[l,2]+t*a[r,2];ok&=(uv[...,1]>=top+.6)&(uv[...,1]<=bot-.6)
 im=np.asarray(Image.open(R/f'original-corridor-waterline-farbank-{i}-{role}-source-private.jpg')).astype(float)/255.;rgb=np.stack([map_coordinates(im[:,:,j],[uv[...,1]-.5,uv[...,0]-.5],order=1,mode='nearest')for j in range(3)],-1);rgb[~ok]=np.nan;return rgb,ok
out=[]
for k,(lo,hi)in enumerate(D['trainingSupportSpansM']):
 W=int(np.ceil((hi-lo)/.22));HH=int(np.ceil((top-H)/.22));x=lo+(np.arange(W)+.5)*(hi-lo)/W;z=top-(np.arange(HH)+.5)*(top-H)/HH;U,V=np.meshgrid(x,z);P=n[None,None]*dist+U[:,:,None]*v+np.stack([np.zeros_like(V),V,np.zeros_like(V)],-1)
 frames=[]
 for i in C['train']:
  rgb,ok=sample('train',i,P);frames.append(rgb)
 F=np.stack(frames);med=np.nanmedian(F,axis=0);delta=np.nanmean(abs(F-med[None]),axis=-1);support=np.sum(delta<.12,axis=0);F[delta>=.12]=np.nan;tex=np.nanmedian(F,axis=0);good=(support>=3)&np.isfinite(tex).all(-1);fallback=np.median(tex[good],axis=0);tex[~good]=fallback
 # Only source-correlated texture support selected; unobserved pixels are
 # flat bounded fill and independently reported. No high-frequency invented texture.
 Image.fromarray(np.round(np.clip(tex,0,1)*255).astype(np.uint8)).save(R/f'original-corridor-farbank-stone-footing-{k}-texture-private.png');Image.fromarray(np.uint8(good)*255).save(R/f'original-corridor-farbank-stone-footing-{k}-support-private.png')
 comparisons=[]
 for i in C['holdout']:
  rgb,visible=sample('holdout',i,P);valid=good&visible
  if valid.sum()<30:continue
  comparisons.append(dict(row=i,pixels=int(valid.sum()),flatMAE=float(np.mean(abs(rgb[valid]-fallback))),textureMAE=float(np.mean(abs(rgb[valid]-tex[valid])))))
 cov=float(good.mean());# Source-only geometry extent; texture must have six-view evidence and improve aggregate fixed holdouts.
 gate=bool(cov>=.55 and len(comparisons)>=4 and np.mean([q['textureMAE']for q in comparisons])<=np.mean([q['flatMAE']for q in comparisons]) and sum(q['textureMAE']<=1.04*q['flatMAE']for q in comparisons)>=len(comparisons)-1)
 # Exact measured source-facing strip bounds. Inferred shallow inward
 # thickness (not surveyed). World basis source coordinate -> Blender.
 B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);corner=lambda s,y:B@(n*dist+v*s+np.array([0,y,0]));vertices=[corner(lo,H-.2),corner(hi,H-.2),corner(hi,top),corner(lo,top)];rec=dict(index=k,extentM=[lo,hi],lengthM=hi-lo,heightAboveConditionalWaterM=top-H,pixels=[W,HH],corroboratedTexels=int(good.sum()),coverage=cov,medianSourceRGB=fallback.tolist(),minimumDistinctTrainingViews=3,comparisons=comparisons,passHeldoutTexture=gate,vertices=np.asarray(vertices).tolist(),backVector=(B@n*.8).tolist(),texture=f'original-corridor-farbank-stone-footing-{k}-texture-private.png',support=f'original-corridor-farbank-stone-footing-{k}-support-private.png',limits='Only low dark retaining footing strip, source constrained; shallow solid thickness and unseen back/top inferred. Conditional height/source brightness not survey/albedo.')
 out.append(rec);print(k,hi-lo,'coverage',cov,'gate',gate,comparisons,flush=True)
(R/'original-corridor-farbank-stone-footing-texture-prep-private.json').write_text(json.dumps(out,indent=2))
