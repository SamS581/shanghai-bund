"""Corroborated training-only fixed photo colors on fitted crown surfaces."""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-guangming-1768';A=J/'signal-guangming-shaft-1778';F=J/'signal-guangming-crown-profile-1793';O=J/'signal-guangming-crown-atlas-1795';O.mkdir(exist_ok=True)
fit=json.load(open(F/'crown-profile-public.json'));rings=np.array(fit['ringsXYZ']);cams={q['row']:q for q in json.load(open(D/'guangming-context-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(A/'shaft-training-extra-public.json'))['views']});train=[q['row']for q in fit['rows']if q['role']=='train'];imgs={};masks={}
for i in train:
 p=D/f'source{i}-guangming-private.jpg';p=p if p.exists()else A/p.name;a=np.asarray(Image.open(p),np.float32)/255;L=np.median(a[:,330:380],axis=1);R=np.median(a[:,720:770],axis=1);t=np.clip((np.arange(a.shape[1])-355)/(745-355),0,1);bg=L[:,None]+(R-L)[:,None]*t[None,:,None];dist=np.linalg.norm(a-bg,axis=2);imgs[i]=a;masks[i]=dist>.065
def project(i,V):
 q=cams[i];C=np.asarray(q['C']);f=np.asarray(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=V-C;z=v@f;return (q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z,z
out={'limits':'Fitted piecewise crown surfaces, only corroborated source colors from 12 training images, sky difference and view normal gated. Transparent unsupported texels; no holdout RGB. Texture trial only; physical structure separately retained.','trainingRows':train,'reservedRows':[62,69,70],'faces':[]}
for k in range(1,len(rings)-1):
 p,q=rings[k],rings[k+1]
 for i in range(len(p)):
  j=(i+1)%len(p);a,b,c,d=p[i],p[j],q[j],q[i];n=np.cross(b-a,d-a);n/=np.linalg.norm(n);cm=(a+b+c+d)/4;cen=(p.mean(0)+q.mean(0))/2
  if n@(cm-cen)<0:n=-n
  W=max(12,round(np.linalg.norm(b-a)*7));H=max(12,round(max(np.linalg.norm(d-a),np.linalg.norm(c-b))*7));u,v=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);V=v[...,None]*(a+(b-a)*u[...,None])+(1-v[...,None])*(d+(c-d)*u[...,None]);colors=[];valid=[];weights=[]
  for r in train:
   C=np.asarray(cams[r]['C']);ray=C-V;frontal=(ray@n)/np.linalg.norm(ray,axis=-1);x,y,z=project(r,V);im=imgs[r];rgb=np.stack([map_coordinates(im[:,:,k2],(y,x),order=1,mode='constant',cval=0)for k2 in range(3)],-1);ok=map_coordinates(masks[r].astype(float),(y,x),order=0,mode='constant',cval=0)>.5;ok&=(frontal>.14)&(z>0)&(y>105)&(y<300)&(x>420)&(x<680);colors.append(rgb);valid.append(ok);weights.append(np.where(ok,frontal/np.maximum(z,1),0))
  C=np.stack(colors);M=np.stack(valid);Wt=np.stack(weights)
  with np.errstate(invalid='ignore'):med=np.nanmedian(np.where(M[...,None],C,np.nan),axis=0);diff=np.nanmean(np.abs(C-med),axis=-1)
  agree=M&(diff<.09);support=agree.sum(0)>=3;sep=np.zeros_like(support)
  for a0 in range(len(train)):
   for b0 in range(a0+1,len(train)):
    if np.linalg.norm(np.asarray(cams[train[a0]]['C'])-cams[train[b0]]['C'])>=12:sep|=agree[a0]&agree[b0]&(np.mean(np.abs(C[a0]-C[b0]),axis=-1)<.12)
  support&=sep
  if support.sum()<30:continue
  best=np.argmax(np.where(agree,Wt,0),axis=0);yy,xx=np.indices(support.shape);rgb=C[best,yy,xx];rgb=np.where((np.nanmean(np.abs(rgb-med),axis=-1)<.055)[...,None],rgb,med);rgb=np.nan_to_num(rgb);alpha=gaussian_filter(support.astype(float),.65)*support;rgba=np.dstack([rgb,alpha]);rgba[~support,:3]=0
  name=f'crown-{k}-{i}-private.png';Image.fromarray(np.uint8(np.clip(rgba*255,0,255))).save(O/name);out['faces'].append({'tier':k,'edge':i,'quadXYZ':[x.tolist()for x in [a,b,c,d]],'outwardNormalXYZ':n.tolist(),'supportedTexels':int(support.sum()),'totalTexels':int(support.size),'texturePrivateFile':name})
(O/'crown-atlas-public.json').write_text(json.dumps(out,indent=2));print('faces',len(out['faces']),'support',sum(q['supportedTexels']for q in out['faces']))
