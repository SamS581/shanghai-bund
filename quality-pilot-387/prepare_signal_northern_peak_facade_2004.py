"""Source-facing facade color and material for the mapped peaked roof
candidate. Training samples only, corroborated across separate views. The
roof silhouette fit and OSM footprint are physical, not an exact building
survey. Unseen surfaces inferred."""
import numpy as np,json,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in D['corrections'].items()};S=json.load(open(R/'northern-peaked-roof-mapshape-private.json'));q=next(t for t in S['results']if t['osmWay']=='446943992');assert q['reserveMedianPx']<2 and q['apexInsideM']>0
P=np.array(q['footprint']);x,y,h,cap,wx,wy,rot=q['params'];base=-3.4;top=h-cap;N,H=512,384;n=len(P);a=(np.arange(N)+.5)/N*n;lo=np.floor(a).astype(int);t=a-lo;xy=P[lo]*(1-t[:,None])+P[(lo+1)%n]*t[:,None];edge=P[(lo+1)%n]-P[lo];normal=np.c_[edge[:,1],-edge[:,0],np.zeros(N)];normal/=np.linalg.norm(normal,axis=1)[:,None];flip=np.sum(normal[:,:2]*(xy-P.mean(0)),axis=1)<0;normal[flip]*=-1
v=1-(np.arange(H)+.5)/H;world=np.zeros((H,N,3));world[:,:,:2]=xy;world[:,:,2]=(base+(top-base)*v)[:,None];P0=world[...,[0,2,1]]*[1,1,-1]
def proj(i,P):
 q=cs[i];vv=(P-C[i])@np.array(q['cameraFrame']).T;uv=np.array(q['principal'])+q['focalPx']*vv[...,:2]/vv[...,2,None]+off[i];d=corr[i];w=(d['xMagnolia']-uv[...,0])/(d['xMagnolia']-d['xClock']);uv+=w[...,None]*[d['relativeDx'],d['relativeDy']];return uv,vv[...,2]
images=[];roof=[]
for i,a in cs.items():
 if a['part']!='training' or i not in corr or str(i) not in S['marks']:continue
 im=np.asarray(Image.open(R/f"{a['prefix']}-{a['part']}{i}-private.jpg").convert('RGB')).astype(np.float32)/255;px,py,_,_,_=S['marks'][str(i)];
 roof.append(np.median(im[int(py+5):int(py+11),int(px-3):int(px+4)],axis=(0,1)));uv,z=proj(i,P0);cam=C[i][[0,2,1]]*[1,-1,1];ray=cam-world;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);facing=(ray*normal[None,:,:]).sum(-1)
 valid=(facing>.25)&(uv[...,0]>px-42)&(uv[...,0]<px+21)&(uv[...,1]>py+24)&(uv[...,1]<py+65)&(z>0)&(v[:,None]>.55)&(v[:,None]<.99)
 rgb=np.stack([map_coordinates(im[:,:,k],[uv[...,1],uv[...,0]],order=1,mode='nearest')for k in range(3)],-1);valid&=(rgb[...,0]<.77)&((rgb[...,0]-rgb[...,2])<.13)&(rgb.mean(-1)>.14);images.append(np.where(valid[...,None],rgb,np.nan))
A=np.stack(images);support=np.isfinite(A[:,:,:,0]).sum(0)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(A,axis=0);diff=np.sqrt(np.nanmean((A-med)**2,axis=-1));agreement=np.sum(np.isfinite(diff)&(diff<.12),axis=0)
good=(support>=4)&(agreement>=4);col=np.nanmedian(np.where(good[...,None],med,np.nan),axis=(0,1));assert good.sum()>700 and np.isfinite(col).all();tex=np.broadcast_to(col,(H,N,3)).copy();tex[good]=med[good];file='northern-peak-source-facade-private.png';maskfile='northern-peak-source-supported-private.png';Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/file);Image.fromarray(np.uint8(good)*255).save(R/maskfile)
out=dict(publicOSMWay=q['osmWay'],height=top,baseWithoutClosingVertex=P.tolist(),baseHeight=base,crownParams=q['params'],roofColor=np.median(np.array(roof),axis=0).tolist(),textureAudit=dict(file=file,maskFile=maskfile,supportedTexels=int(good.sum()),totalTexels=H*N,coverage=float(good.mean()),fallbackColor=col.tolist(),trainingViews=len(images),limits='Actual observed source-facing upper glass only; rest inferred. No surveyed footprint or building name claim.'));(R/'northern-peak-textured-private.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k not in ('baseWithoutClosingVertex','crownParams')},flush=True)
