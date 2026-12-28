"""Texture lower skyline shoulder hypothesis inside public mapped site using
only training views and independently marked shoulders. The central tower and
overlapping lower historical buildings are excluded. Unobserved parts inferred."""
import numpy as np,json,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));marks={int(i):v for i,v in Q['marks'].items()};off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in D['corrections'].items()}
S=json.load(open(R/'west-lower-roof-shoulder-marks-private.json'));q=json.load(open(R/'western-citic-lower-shoulder-depthconstraint-association-private.json'))[0];P=np.asarray(q['footprint']);h=q['roofHeightScene'];N,H=512,384;base=-3.4;n=len(P);a=(np.arange(N)+.5)/N*n;lo=np.floor(a).astype(int);t=a-lo;xy=P[lo]*(1-t[:,None])+P[(lo+1)%n]*t[:,None];edge=P[(lo+1)%n]-P[lo];normal=np.c_[edge[:,1],-edge[:,0],np.zeros(N)];normal/=np.linalg.norm(normal,axis=1)[:,None];flip=np.sum(normal[:,:2]*(xy-P.mean(0)),axis=1)<0;normal[flip]*=-1
v=1-(np.arange(H)+.5)/H;world=np.zeros((H,N,3));world[:,:,:2]=xy;world[:,:,2]=(base+(h-base)*v)[:,None];P0=world[...,[0,2,1]]*[1,1,-1]
def proj(i,P):
 q=cs[i];vv=(P-C[i])@np.array(q['cameraFrame']).T;uv=np.array(q['principal'])+q['focalPx']*vv[...,:2]/vv[...,2,None]+off[i];d=corr[i];w=(d['xMagnolia']-uv[...,0])/(d['xMagnolia']-d['xClock']);uv+=w[...,None]*[d['relativeDx'],d['relativeDy']];return uv,vv[...,2]
images=[]
for i,a in cs.items():
 if a['part']!='training' or i not in corr or str(i) not in S:continue
 im=np.asarray(Image.open(R/f"{a['prefix']}-{a['part']}{i}-private.jpg").convert('RGB')).astype(np.float32)/255
 uv,z=proj(i,P0);cam=C[i][[0,2,1]]*[1,-1,1];ray=cam-world;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);facing=(ray*normal[None,:,:]).sum(-1);l,rr,top=S[str(i)]['mark'];ul,ur,_=marks[i][1]
 valid=(facing>.25)&(uv[...,0]>l+1)&(uv[...,0]<rr-1)&(uv[...,1]>top+4)&(uv[...,1]<top+21)&((uv[...,0]<ul-1)|(uv[...,0]>ur+1))&(z>0)&(v[:,None]>.78)&(v[:,None]<.99)
 rgb=np.stack([map_coordinates(im[:,:,k],[uv[...,1],uv[...,0]],order=1,mode='nearest')for k in range(3)],-1);valid&=(rgb[...,0]<.77)&((rgb[...,0]-rgb[...,2])<.11)&(rgb.mean(-1)>.15)
 images.append(np.where(valid[...,None],rgb,np.nan))
A=np.stack(images);support=np.isfinite(A[:,:,:,0]).sum(0)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(A,axis=0);diff=np.sqrt(np.nanmean((A-med)**2,axis=-1));agreement=np.sum(np.isfinite(diff)&(diff<.12),axis=0)
good=(support>=4)&(agreement>=4);col=np.nanmedian(np.where(good[...,None],med,np.nan),axis=(0,1));assert good.sum()>700 and np.isfinite(col).all()
tex=np.broadcast_to(col,(H,N,3)).copy();tex[good]=med[good];file='western-citic-lower-source-facade-private.png';maskfile='western-citic-lower-source-supported-private.png';Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/file);Image.fromarray(np.uint8(good)*255).save(R/maskfile)
out=dict(publicOSMWay=q['publicOSMWay'],height=h,baseWithoutClosingVertex=P.tolist(),baseHeight=base,textureAudit=dict(file=file,maskFile=maskfile,supportedTexels=int(good.sum()),totalTexels=H*N,coverage=float(good.mean()),fallbackColor=col.tolist(),trainingViews=len(images),limits='Observed lower shoulder training pixels only; central upper tower excluded. Other facade and roof inferred; no surveyed footprint claim.'))
(R/'western-citic-lower-textured-private.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='baseWithoutClosingVertex'},flush=True)

