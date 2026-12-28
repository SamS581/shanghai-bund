"""Constrained multi-view stereo on the underfilled western skyline, using
actual calibrated source-only photos with predeclared reserved views.
This targets the central stepped silhouette, not foreground people or sky.
Geometry is rejected if the long-baseline cost lacks depth distinctiveness.
No image-space backdrop, no inferred building identity or private source data
embedded in this workflow."""
from pathlib import Path
import numpy as np,json,sys
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,uniform_filter,median_filter,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));M={int(i):np.array(v) for i,v in Q['marks'].items()};off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()}
dual='--dual' in sys.argv
corr={int(i):v for i,v in json.load(open(R/'west-dual-anchor-differential-private.json'))['corrections'].items()} if dual else {}
def correction(i,uv,inverse=False):
 if i not in corr:return uv
 d=corr[i];xM=d['xMagnolia'];xC=d['xClock'];L=xM-xC;dx=d['relativeDx'];dy=d['relativeDy'];u=uv.copy()
 if inverse:
  u[...,0]=(u[...,0]-xM*dx/L)/(1-dx/L);w=(xM-u[...,0])/L;u[...,1]-=w*dy
 else:
  w=(xM-u[...,0])/L;u[...,0]+=w*dx;u[...,1]+=w*dy
 return u
tag='-dual' if dual else ''
# Images with obvious source motion streaks in the source-only roof strip
# are excluded from training references, before any reserve comparison.
r=68;refs=[45,46,52,56,59,70,74,78,80,82];assert all(cs[i]['part']=='training'for i in [r,*refs])
def read(i):
 q=cs[i];return np.asarray(Image.open(R/f"{q['prefix']}-{q['part']}{i}-private.jpg").convert('RGB')).astype(np.float32)/255
def proj(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return correction(i,np.array(q['principal'])+q['focalPx']*v[...,:2]/v[...,2,None]+off[i]),v[...,2]
# Central high roof and broader low wing; trim near historic foreground and
# keep only source-neutral blue/gray connected skyline appearance.
x0=int(M[r][0,1]+3);x1=int(M[r][2,0]-3);y0=int(M[r][1,2]-4);y1=221
ref=read(r);crop=ref[y0:y1,x0:x1];hh,ww=crop.shape[:2];yy,xx=np.meshgrid(np.arange(y0,y1)+.5,np.arange(x0,x1)+.5,indexing='ij')
a=(correction(r,np.stack([xx,yy],-1),inverse=True)-np.array(cs[r]['principal'])-off[r])/cs[r]['focalPx'];ray=np.dstack([a,np.ones_like(a[...,0])])@np.array(cs[r]['cameraFrame'])
# Ref camera normalized Z depth; labels world distance along calibrated ray.
mask=(crop[:,:,0]<.77)&((crop[:,:,0]-crop[:,:,2])<.115)&(crop.mean(-1)>.11)&(crop.mean(-1)<.72)
# Exclude unobserved low foreground where parapets/roofs overlap;
# target center and the two immediately adjacent shoulders only.
assert mask.sum()>500,(hh,ww,mask.sum())
depths=1/np.linspace(1/300.,1/2900.,112)
# Features use both native color and zero-mean local luminance variation.
# Robust scale suppresses lighting/exposure differences without synthesizing
# image features. Local variance normalization remains bounded for smooth sky.
def feature(im):
 y=im@np.array([.2126,.7152,.0722],np.float32);mu=gaussian_filter(y,2.2);var=gaussian_filter((y-mu)**2,2.2);f=(y-mu)/(np.sqrt(var)+.025);return np.concatenate([im,f[...,None]],-1)
F=feature(ref)[y0:y1,x0:x1];images={i:feature(read(i))for i in refs};errors=[];lo=refs[:5];hi=refs[5:]
for n,d in enumerate(depths):
 P=C[r]+ray*d;cost=[]
 for i in refs:
  uv,z=proj(i,P);u,v=uv[...,0]-.5,uv[...,1]-.5
  ft=images[i];val=np.stack([map_coordinates(ft[:,:,k],[v,u],order=1,mode='nearest')for k in range(4)],-1)
  valid=(z>0)&(u>3)&(u<1496)&(v>3)&(v<596)
  color=np.mean(np.abs(F[:,:,:3]-val[:,:,:3]),-1)
  texture=np.minimum(abs(F[:,:,3]-val[:,:,3]),1.2)
  err=uniform_filter(np.where(valid,color+.075*texture,1.),size=5)
  cost.append(err)
 cost=np.stack(cost);a=np.sort(cost[:len(lo)],axis=0);b=np.sort(cost[len(lo):],axis=0)
 # Require agreement from both directions along the capture path; use 3
 # of 5 per group rather than one lucky near-identical frame.
 err=.5*(a[:3].mean(0)+b[:3].mean(0))
 errors.append(err)
 if n%25==0:print('sweep',n,'depth',round(d,1),flush=True)
E=np.stack(errors);idx=E.argmin(0);best=np.take_along_axis(E,idx[None],axis=0)[0];dep=depths[idx]
# Compare to a sufficiently different geometric solution rather than adjacent
# nearly equivalent inverse-depth bins. Low local texture or boundary hits
# are rejected; far depth only accepted if broad feature cost is distinct.
sep=np.abs(depths[:,None,None]-dep[None])>np.maximum(70.,.12*dep)[None]
second=np.min(np.where(sep,E,np.inf),axis=0);ratio=(second-best)/np.maximum(best,.01);refY=crop.mean(-1);texture=np.sqrt(np.maximum(0,uniform_filter(refY**2,5)-uniform_filter(refY,5)**2))
good=mask&(idx>1)&(idx<len(depths)-2)&(best<.12)&(ratio>.075)&(texture>.006)
P=C[r]+ray*dep[...,None]
# Independent source-photo color evidence at the projected location. No
# reserve texture used to optimize the sweep or source geometry. Exclude
# points projecting outside the source's same target silhouette.
records=[]
for i in sorted(j for j in cs if cs[j]['part']=='reserve'):
 uv,z=proj(i,P);u,v=uv[...,0]-.5,uv[...,1]-.5;im=read(i);val=np.stack([map_coordinates(im[:,:,k],[v,u],order=1,mode='nearest')for k in range(3)],-1)
 v0=(u>M[i][0,1]+1)&(u<M[i][2,0]-1)&(v>M[i][1,2]-3)&(v<224)&(z>0)
 support=good&v0;err=np.mean(abs(val-crop),-1)
 records.append(dict(row=i,projectedPoints=int(support.sum()),medianRGB=float(np.median(err[support]))if support.any()else None,fractionBelowPointOne=float(np.mean(err[support]<.1))if support.any()else None))
# Keep exact points, colors and confidence in private local data.
np.savez_compressed(R/f'western-stepped-stereo-points{tag}-private.npz',points=P[good],colors=crop[good],depth=dep[good],score=best[good],ratio=ratio[good],displayDepth=dep,confidenceMask=good)
def enc(d):
 x=np.clip(np.log(d/300)/np.log(2900/300),0,1)
 return np.uint8(np.dstack([x,1-abs(x-.5)*2,1-x])*255)
depthvis=enc(dep);depthvis[~good]=[25,25,25];overlay=np.uint8(np.clip(crop*255,0,255));overlay[good]=np.uint8(.45*overlay[good]+.55*depthvis[good])
sheet=Image.new('RGB',(800,215),'#242424');dr=ImageDraw.Draw(sheet)
for j,(lab,img)in enumerate([('source',np.uint8(crop*255)),('accepted depth',depthvis),('source overlay',overlay)]):
 im=Image.fromarray(img).resize((260,190),Image.Resampling.NEAREST);sheet.paste(im,(j*266,20));dr.text((j*266+4,3),lab,fill='white')
sheet.save(R/f'western-stepped-stereo-review{tag}-private.jpg')
summary=dict(trainingReference=r,trainingNeighbors=refs,reserveViews=records,depthHypotheses=len(depths),sourceMaskPixels=int(mask.sum()),acceptedPoints=int(good.sum()),depthQuantilesM=np.quantile(dep[good],[.05,.25,.5,.75,.95]).tolist()if good.any()else [],distinctivenessMedian=float(np.median(ratio[good]))if good.any()else None,limits='Longitudinal camera baseline and distant source blur leave some depth ambiguity; only planning and source-reprojection evidence, no selected physical mesh or exact building identity.')
(R/f'western-stepped-stereo-report{tag}-private.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
