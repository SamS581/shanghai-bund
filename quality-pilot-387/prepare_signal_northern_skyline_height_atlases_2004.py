"""Reproject real source RGB on physically fitted candidate city facades.
Restrict to visible upper surfaces and reject non-corroborated source colors.
Unseen lower and back surfaces are explicitly color estimates."""
from pathlib import Path
import numpy as np,json,warnings
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-missing-skyline-height-candidates-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);images={i:np.asarray(Image.open(R/f'northern-missing-skyline-training{i}-private.jpg').convert('RGB')).astype(float)/255 for i,q in cs.items()if q['part']=='training'}
N,H=384,192;out=[]
def project(i,P):
 q=cs[i];v=(P@B-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[...,:2]/v[...,2,None],v[...,2]
for q in Q:
 if not q['candidate']:continue
 P=np.array(q['mappedBase']);P=P[:-1] if np.linalg.norm(P[0]-P[-1])<.001 else P;P+=np.array(q['mapOffsetM']);n=len(P);a=(np.arange(N)+.5)/N*n;lo=np.floor(a).astype(int);t=a-lo;xy=P[lo]*(1-t[:,None])+P[(lo+1)%n]*t[:,None];edge=P[(lo+1)%n]-P[lo];normal=np.c_[edge[:,1],-edge[:,0],np.zeros(N)];normal/=np.linalg.norm(normal,axis=1)[:,None];flip=np.sum(normal[:,:2]*(xy-P.mean(0)),axis=1)<0;normal[flip]*=-1
 v=1-(np.arange(H)+.5)/H;world=np.zeros((H,N,3));world[:,:,:2]=xy;world[:,:,2]=(-3.4+(q['height']+3.4)*v)[:,None];imgs=[]
 for i,im in images.items():
  uv,z=project(i,world);a=C[i]@B.T-world;a/=np.linalg.norm(a,axis=-1,keepdims=True);facing=(a*normal[None,:,:]).sum(-1)
  valid=(facing>.30)&(uv[...,0]>0)&(uv[...,0]<im.shape[1]-1)&(uv[...,1]>35)&(uv[...,1]<285)&(z>0)&(v[:,None]>.32)&(v[:,None]<.99)
  rgb=np.stack([map_coordinates(im[:,:,k],[uv[...,1],uv[...,0]],order=1,mode='nearest')for k in range(3)],-1);valid&=(rgb[...,0]<.79)&((rgb[...,0]-rgb[...,2])<.15)&(rgb.mean(-1)>.08)
  imgs.append(np.where(valid[...,None],rgb,np.nan))
 A=np.stack(imgs);support=np.isfinite(A[:,:,:,0]).sum(0)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(A,axis=0);diff=np.sqrt(np.nanmean((A-med)**2,axis=-1));agreement=np.sum(np.isfinite(diff)&(diff<.12),axis=0)
 good=(support>=2)&(agreement>=2);col=np.nanmedian(np.where(good[...,None],med,np.nan),axis=(0,1))
 if good.sum()<700 or not np.isfinite(col).all():print(q['publicOSMWay'],'insufficient corroborated appearance',int(good.sum()));continue
 tex=np.broadcast_to(col,(H,N,3)).copy();tex[good]=med[good];file=f"northern-missing-skyline-{q['publicOSMWay']}-atlas-private.png";Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/file)
 q['textureAudit']={'file':file,'supportedTexels':int(good.sum()),'totalTexels':H*N,'fallbackColor':col.tolist(),'coverage':float(good.mean()),'limits':'Training source-derived upper wall color, 2-view RGB agreement only; occlusions and unseen geometry remain uncertain.'};q['baseWithoutClosingVertex']=P.tolist();out.append(q);print(q['publicOSMWay'],q['textureAudit'],flush=True)
(R/'northern-missing-skyline-textured-candidates-private.json').write_text(json.dumps(out,indent=2))
