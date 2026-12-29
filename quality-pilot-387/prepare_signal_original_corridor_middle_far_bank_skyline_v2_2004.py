"""Bounded depth-varying far-bank facade and narrow ground-contact layer for the empty skyline
sector. Geometry interpolates qualified multi-view depth tracks, projected
source color/silhouette requires >=3 training views, unknowns transparent.
Not a surveyed building footprint or full building reconstruction."""
import json,zipfile,io,numpy as np,cv2,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter1d,maximum_filter,gaussian_filter
from scipy.interpolate import PchipInterpolator,RegularGridInterpolator
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=json.load(open(R/'original-corridor-middle-pudong-train-cameras-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);D=json.load(open(R/'original-corridor-middle-pudong-tracks-private.json'));Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];q=next(v for v in C if v['row']==83);O=B@np.asarray(q['cameraLocalM']);A=np.asarray(q['cameraFrame']);f=q['focalPx'];pr=np.array(q['principal']);W=np.array([p['world']for p in D]);v=(W-O)@B@A.T;px=pr+f*v[:,:2]/v[:,2:];ranges=np.linalg.norm(W[:,:2]-O[:2],axis=1);valid=(ranges>1100)&(ranges<2400)&(px[:,0]>0)&(px[:,0]<380)&(px[:,1]<405)&(px[:,1]>90)
# Piecewise robust horizontal range from verified 3D source feature tracks.
binX=[];binD=[];counts=[]
for x in np.arange(5,381,14):
 m=valid&(abs(px[:,0]-x)<14)
 if m.sum()>=2:binX.append(x);binD.append(float(np.median(ranges[m])));counts.append(int(m.sum()))
assert len(binX)>=8
xs=np.linspace(8,365,96);smooth=gaussian_filter1d(np.array(binD),.8);distance=np.clip(PchipInterpolator(binX,smooth,extrapolate=True)(xs),1100,2400)
# Reference view horizontal directions; vertical ribbon is constrained by
# source color/silhouette mask rather than arbitrary rectangular sky fill.
def ray(x,y):
 l=np.stack([(x-pr[0])/f,(y-pr[1])/f,np.ones_like(x)],-1)@A@B.T;return l
dir=ray(xs,np.full_like(xs,pr[1]));dxy=dir[:,:2]/np.linalg.norm(dir[:,:2],axis=1,keepdims=True);xy=O[:2]+dxy*distance[:,None];t=ray(xs,np.full_like(xs,140.));hi=O[2]+distance*t[:,2]/np.linalg.norm(t[:,:2],axis=1);lo=np.full_like(hi,-20.);assert np.all(hi>lo)
V=np.stack([np.c_[xy,lo],np.c_[xy,hi]],1);F=[[2*i,2*i+1,2*(i+1)+1,2*(i+1)]for i in range(len(xs)-1)];U=np.stack([np.c_[np.linspace(0,1,len(xs)),np.zeros(len(xs))],np.c_[np.linspace(0,1,len(xs)),np.ones(len(xs))]],1)
nu,nv=920,480;u=(np.arange(nu,dtype=np.float32)+.5)/nu;y=1-(np.arange(nv,dtype=np.float32)+.5)/nv;a,b=np.meshgrid(u,y);interp=RegularGridInterpolator((np.linspace(0,1,len(xs)),[0.,1.]),V,bounds_error=False,fill_value=None);world=interp(np.stack([a,b],-1)).astype(np.float32)
colors=[];gates=[];dists=[]
for c in C:
 row=c['row'];assert c['part']=='train';im=cv2.imread(str(R/f'original-corridor-middle-pudong-{row}-train-source-private.jpg'))[...,::-1].copy();p=P[row];camera=(B@np.asarray(c['cameraLocalM'])).astype(np.float32);M=np.asarray(c['cameraFrame'],np.float32);v=(world-camera)@B.astype(np.float32)@M.T;px=np.asarray(c['principal'])+c['focalPx']*v[...,:2]/v[...,2:]
 # Reproject source semantic mask and refine the quantized sky boundaries
 # with a robust smooth RGB sky fit. Exclude lower water, pedestrians and lamps.
 W0,H0=c['resolution'];gx,gy=np.meshgrid(np.arange(W0,dtype=np.float32)+.5,np.arange(H0,dtype=np.float32)+.5);d=np.stack([(gx-c['principal'][0])/c['focalPx'],(gy-c['principal'][1])/c['focalPx'],np.ones_like(gx)],-1)@M;d/=np.linalg.norm(d,axis=-1,keepdims=True);r=d@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"train/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-el/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)]
 X=(gx-W0/2)/W0;Y=(gy-H0/2)/H0;design=np.stack([np.ones_like(X),X,Y,X*X,Y*Y,X*Y],-1).astype(np.float32);m=(label==10)&(gy<370);x0=design[m][::6];rgb=im[m][::6].astype(np.float32)/255.
 beta=np.linalg.lstsq(x0,rgb,rcond=None)[0];err=np.mean(abs(x0@beta-rgb),axis=1);ok=err<.045;beta=np.linalg.lstsq(x0[ok],rgb[ok],rcond=None)[0];sky=design@beta;nonSky=np.mean(abs(im.astype(np.float32)/255.-sky),-1)>.055
 # Far-city semantic support permits genuine edge pixels slightly outside
 # the low-resolution label; reject near lamp and pure sky.
 candidate=maximum_filter((label==2)|(label==6),size=9)&nonSky&(gy<405)&(gy>12)
 candidate&=~((im[:,:,0]>235)&(im[:,:,1]>210)&(im[:,:,2]<205)) # glary near lamps
 # Narrow low-world-height shoreline band only, where source static classes
 # and color agree across at least five independent panoramas. Water-label
 # unknowns and boats/near lamps are excluded; no arbitrary opaque fill.
 bankCandidate=maximum_filter(np.isin(label,[2,4,6,7,8,9]),size=3)&nonSky&(gy>350)&(gy<405)
 bankCandidate&=~((im[:,:,0]>235)&(im[:,:,1]>210)&(im[:,:,2]<205))
 mx=px[...,0].astype(np.float32)-.5;my=px[...,1].astype(np.float32)-.5;col=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);gate=cv2.remap(candidate.astype(np.uint8),mx,my,cv2.INTER_NEAREST)>0;bankGate=cv2.remap(bankCandidate.astype(np.uint8),mx,my,cv2.INTER_NEAREST)>0;gate|=bankGate&(world[...,2]<30)
 good=gate&(v[...,2]>200)&(px[...,0]>1)&(px[...,0]<W0-10)&(px[...,1]>10)&(px[...,1]<H0-10);colors.append(col);gates.append(good);dists.append(np.linalg.norm(v,axis=-1).astype(np.float32))
 del design,sky,d,r,label,L,candidate,bankCandidate,bankGate,nonSky,v,px,im
T=np.stack(colors);Q=np.stack(gates);Ds=np.stack(dists);tex=np.zeros((nv,nu,3),np.uint8);mask=np.zeros((nv,nu),bool);silhouette=np.zeros((nv,nu),bool)
for a0 in range(0,nu,100):
 b0=min(a0+100,nu);c=T[:,:,a0:b0].astype(np.float32)/255;q0=Q[:,:,a0:b0]
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(q0[...,None],c,np.nan),axis=0)
 err=np.mean(abs(c-med),-1);ok=q0&(err<.085);bank=world[:,a0:b0,2]<30;good=np.where(bank,ok.sum(0)>=5,ok.sum(0)>=3);pick=np.argmin(np.where(ok,Ds[:,:,a0:b0]+250*err,np.inf),axis=0);best=np.take_along_axis(T[:,:,a0:b0],pick[None,...,None],axis=0)[0];shape=np.where(bank,q0.sum(0)>=6,q0.sum(0)>=4);fallback=shape&~good;best[fallback]=np.uint8(np.clip(np.nan_to_num(med[fallback],nan=0.)*255,0,255));tex[:,a0:b0]=best;mask[:,a0:b0]=good;silhouette[:,a0:b0]=shape|good
# Preserve unknowns as transparency; nearest source color dilation only under
# the antialias mask prevents black edge artifacts, not invented coverage.
from scipy.ndimage import distance_transform_edt
assert mask.sum()>3000
ind=distance_transform_edt(~silhouette,return_distances=False,return_indices=True);tex[~silhouette]=tex[ind[0][~silhouette],ind[1][~silhouette]]
soft=gaussian_filter(silhouette.astype(np.float32),.6)*silhouette
Image.fromarray(tex).save(R/'original-corridor-middle-far-bank-skyline-v2-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(soft*255)).save(R/'original-corridor-middle-far-bank-skyline-v2-mask-private.png')
rec=dict(vertices=V.reshape(-1,3).tolist(),faces=F,uv=U.reshape(-1,2).tolist(),rangeBins=len(binX),qualifiedTrackCount=int(valid.sum()),rangeMedianM=float(np.median(distance)),rangeMinM=float(distance.min()),rangeMaxM=float(distance.max()),trainingViewCount=len(C),supportedTexels=int(mask.sum()),atlasPixels=[nu,nv],supportedFraction=float(mask.mean()),lowBankStrictTexels=int((mask&(world[...,2]<30)).sum()),lowBankSilhouetteSupportTexels=int((silhouette&(world[...,2]<30)).sum()),silhouetteSupportedTexels=int(silhouette.sum()),fallbackMedianColorTexels=int((silhouette&~mask).sum()),limits='Bounded middle far-skyline continuous vertical ribbon inferred from source depth tracks; unknowns transparent, Upper building >=3 color agreeing source images or >=4 silhouette; bounded low bank requires >=5 strict color or >=6 silhouette support. Static-source classes only within low geometry/horizon, no opaque inferred gap closure. Not a complete surveyed skyline or day/night material.')
(R/'original-corridor-middle-far-bank-skyline-v2-prep-private.json').write_text(json.dumps(rec,indent=2));print({k:v for k,v in rec.items()if k not in ('vertices','faces','uv')})
