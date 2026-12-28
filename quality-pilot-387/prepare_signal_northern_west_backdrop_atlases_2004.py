"""Reproject observed west-side background tower color on bounded mapped
roof candidates. Restrict to upper photo-correspondent, cool/gray source
wall samples with multi-view RGB corroboration. No private images included
or unseen facade accuracy claim."""
from pathlib import Path
import numpy as np,json,warnings
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-west-backdrop-candidates-private.json'));T=json.load(open(R/'northern-west-backdrop-mapsearch-fit-private.json'));marks={int(i):v for i,v in T['marks'].items()};A=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));off={int(i):np.array(v)for i,v in A['independentAnchorOffsets'].items()};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
images={i:np.asarray(Image.open(R/f'northern-missing-skyline-training{i}-private.jpg').convert('RGB')).astype(float)/255 for i,q in cs.items()if q['part']=='training'}
N,H=384,192;out=[]
def project(i,P):
 q=cs[i];v=(P@B-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[...,:2]/v[...,2,None]+off[i],v[...,2]
for q in Q:
 P=np.array(q['baseWithoutClosingVertex']);n=len(P);a=(np.arange(N)+.5)/N*n;lo=np.floor(a).astype(int);t=a-lo;xy=P[lo]*(1-t[:,None])+P[(lo+1)%n]*t[:,None];edge=P[(lo+1)%n]-P[lo];normal=np.c_[edge[:,1],-edge[:,0],np.zeros(N)];normal/=np.linalg.norm(normal,axis=1)[:,None];flip=np.sum(normal[:,:2]*(xy-P.mean(0)),axis=1)<0;normal[flip]*=-1
 # Use the known lower ground datum until actual proxy support sets the final
 # upper mass base; UV is calibrated over the full height and remapped later.
 base=-3.4;v=1-(np.arange(H)+.5)/H;world=np.zeros((H,N,3));world[:,:,:2]=xy;world[:,:,2]=(base+(q['height']-base)*v)[:,None];imgs=[]
 for i,im in images.items():
  uv,depth=project(i,world);a=C[i]@B.T-world;a/=np.linalg.norm(a,axis=-1,keepdims=True);facing=(a*normal[None,:,:]).sum(-1);left,right,top=marks[i][q['target']]
  valid=(facing>.25)&(uv[...,0]>left+1)&(uv[...,0]<right-1)&(uv[...,1]>top+1)&(uv[...,1]<min(top+48,245))&(depth>0)&(v[:,None]>.46)&(v[:,None]<.99)
  rgb=np.stack([map_coordinates(im[:,:,k],[uv[...,1],uv[...,0]],order=1,mode='nearest')for k in range(3)],-1);valid&=(rgb[...,0]<.76)&((rgb[...,0]-rgb[...,2])<.09)&(rgb.mean(-1)>.09)
  imgs.append(np.where(valid[...,None],rgb,np.nan))
 A=np.stack(imgs);support=np.isfinite(A[:,:,:,0]).sum(0)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(A,axis=0);diff=np.sqrt(np.nanmean((A-med)**2,axis=-1));agreement=np.sum(np.isfinite(diff)&(diff<.12),axis=0)
 good=(support>=2)&(agreement>=2);col=np.nanmedian(np.where(good[...,None],med,np.nan),axis=(0,1))
 if good.sum()<700 or not np.isfinite(col).all():print(q['publicOSMWay'],'insufficient data',good.sum());continue
 tex=np.broadcast_to(col,(H,N,3)).copy();tex[good]=med[good];file=f"northern-west-backdrop-{q['publicOSMWay']}-atlas-private.png";Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/file)
 q['textureAudit']=dict(file=file,supportedTexels=int(good.sum()),totalTexels=H*N,coverage=float(good.mean()),fallbackColor=col.tolist(),limits='Observed upper wall only; lower/back unseen color inferred.');out.append(q);print(q['publicOSMWay'],q['textureAudit'],flush=True)
(R/'northern-west-backdrop-textured-private.json').write_text(json.dumps(out,indent=2))
