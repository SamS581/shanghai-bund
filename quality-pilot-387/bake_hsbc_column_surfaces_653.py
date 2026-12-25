"""Bake observed shaft stone color on measured fluted cylinders, keeping
native image contributions constrained to front-facing measured shaft
bounds and rejecting known foreground occlusion. No held-out source."""
from pathlib import Path
import numpy as np, json,cv2
from PIL import Image
p=Path('quality-pilot-387/hsbc-front-646');r=json.load(open(p/'portico-fit-647-private.json'));s=json.load(open(p/'column-radius-fit-648-private.json'));m={q['key']:q for q in json.load(open(p/'manifest.json'))['sources']}
rad=s['commonRadiusM'];lo=r['shaftBottomY']+.4;hi=r['shaftTopY']-.3;W,H=256,512
phi=(np.arange(W)+.5)*2*np.pi/W;y=hi-(np.arange(H)+.5)/H*(hi-lo);Y,A=np.meshgrid(y,phi,indexing='ij');rr=rad*(1-.10*(Y-lo)/(hi-lo))-.033*(.5+.5*np.cos(24*A));N=np.stack([np.cos(A),np.zeros_like(A),np.sin(A)],-1);reports=[]
for col,xyz in enumerate(r['columnTopWorldM']):
 X=np.stack([xyz[0]+rr*np.cos(A),Y,xyz[2]+rr*np.sin(A)],-1);values=[];weights=[];used=[]
 for k,spans in s['observations'].items():
  q=m['view-'+k];im=np.asarray(Image.open(p/(q['key']+'.jpg')).convert('RGB'),dtype='f4')/255;C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);K=np.array(q['intrinsicsNormalized']);h,w=im.shape[:2]
  T=(X-C)@R.T;uv=(T[...,:2]/T[...,2:]*K[:2]+K[2:])*[w,h];u,v=uv[...,0].astype('f4'),uv[...,1].astype('f4');V=C-X;V/=np.linalg.norm(V,axis=-1,keepdims=True);front=(N*V).sum(-1)
  # Corresponding measured axis endpoints determine true per-height image center.
  obs=r['observations'][k][str(col)];top=np.array(obs[0]);bot=np.array(obs[1] if obs[1] is not None else [top[0],top[1]+144.]);t=np.clip((v-top[1])/(bot[1]-top[1]),0,1);center=top[0]+t*(bot[0]-top[0]);half=(spans[col][1]-spans[col][0])*.5
  # Permit subpixel axis discrepancies while eroding outside column boundary.
  mask=(front>.18)&(abs(u-center)<half*.84)&(v>top[1]+3)&(v<bot[1]-3)&(u>1)&(u<w-2)&(v>1)&(v<h-2)
  if k=='160' and col in (0,1):mask&=v<800
  if k=='135' and col==3:mask&=v<819
  if k=='190' and col==3:mask&=v<841
  # Other shafts are actual measured geometry: reject rays crossing them.
  D=C-X;D2=D[...,[0,2]]
  for j,b in enumerate(r['columnTopWorldM']):
   if j==col:continue
   T2=np.array([b[0],b[2]])-X[...,[0,2]];t2=(D2*T2).sum(-1)/np.maximum((D2*D2).sum(-1),1e-5);dist=np.linalg.norm(T2-t2[...,None]*D2,axis=-1);yh=Y+t2*D[...,1];mask&=~((t2>.001)&(t2<.999)&(dist<rad)&(yh>=lo)&(yh<=hi))
  color=cv2.remap(im,u,v,cv2.INTER_LINEAR);values.append(color);weights.append(np.maximum(front,0)**2*mask);used.append(k)
 V=np.stack(values);ws=np.stack(weights);med=np.sum(V*ws[...,None],0)/np.maximum(ws.sum(0)[...,None],1e-8);difference=np.mean(abs(V-med[None]),axis=-1)
 # Keep agreeing photo radiance only; one-source is not presented as measured color.
 keep=(ws>0)&(difference<.115);ws*=keep;med=np.sum(V*ws[...,None],0)/np.maximum(ws.sum(0)[...,None],1e-8);count=keep.sum(0);mask=(count>=2);alpha=np.clip(cv2.distanceTransform(mask.astype('u1'),cv2.DIST_L2,3)/3,0,1)
 # seam at zero angle lies on front; periodic padding not needed because it is same geometry
 rgba=np.concatenate([med,alpha[...,None]],-1);Image.fromarray(np.clip(rgba*255,0,255).astype('u1'),'RGBA').save(p/f'column-{col}-653-rgba.png')
 reports.append(dict(column=col,sources=used,texelsSupported=int(mask.sum()),coverage=float(mask.mean()),observedMean=np.mean(med[mask],axis=0).tolist() if mask.any() else None))
(p/'column-bake-653-public.json').write_text(json.dumps({'rows':reports,'limits':'Training-only cross-supported native stone radiance on approximate fluted physical shaft, not measured diffuse reflectance. Unobserved backs remain physical stone.'},indent=2));print(reports)
