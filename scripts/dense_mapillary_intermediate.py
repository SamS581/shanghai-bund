"""Independent spherical depth sweeps for the two interleaved 2026
panoramas using static masks from reprojected, validated anchor surfaces.
At least two reference images must photometrically agree and one existing
dense depth must geometrically agree. CC BY-SA 4.0 source imagery."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import median_filter
p=argparse.ArgumentParser();p.add_argument('frames',type=Path);p.add_argument('anchor_dense',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(2);old=json.load(open('data/reconstruction/mapillary-2026-refined.json'))['poses'];new=json.load(open('data/reconstruction/mapillary-2026-intermediate.json'))['poses'];poses=old+new
C=np.array([v['cameraLocalM'] for v in poses],np.float32);R=np.array([v['rotationCameraToWorld'] for v in poses],np.float32)
imgs=[cv2.imread(str(a.frames/(v['id']+'.jpg'))) for v in poses]
gray=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)/255 for im in imgs]
def normal(g):
 mean=cv2.boxFilter(g,-1,(9,9));std=np.sqrt(np.maximum(cv2.boxFilter(g*g,-1,(9,9))-mean*mean,.00004));return (g-mean)/std,std
N=[normal(g) for g in gray];Q=[np.load(a.anchor_dense/f'dense-{i}.npz') for i in range(3)]
def remap(im,u,v,mode=cv2.INTER_LINEAR):return cv2.remap(im,u,v,mode,borderMode=cv2.BORDER_CONSTANT)
def projection(X,j):
 d=(X-C[j])@R[j];dist=np.linalg.norm(d,axis=-1);u=np.arctan2(d[...,0],-d[...,2])%(2*np.pi)*2048/(2*np.pi);v=np.arccos(np.clip(d[...,1]/dist,-1,1))*1024/np.pi;return u.astype(np.float32),v.astype(np.float32),dist
u,v=np.meshgrid(np.arange(1024,2048,2,dtype=np.float32),np.arange(320,540,2,dtype=np.float32));H,W=u.shape;az=u/2048*2*np.pi;el=(.5-v/1024)*np.pi;rays=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
levels=np.geomspace(25,250,181).astype(np.float32);rows=[]
for i in (3,4):
 # Sparse projection of observed anchor depth provides a conservative
 # architectural search mask; not the depth values used in the sweep.
 mask=np.zeros((H,W),np.uint8)
 for q in Q:
  x,y,_=projection(q['world'][q['valid']],i);x=np.rint((x-1024)/2).astype(int);y=np.rint((y-320)/2).astype(int);ok=(x>=0)&(x<W)&(y>=0)&(y<H);mask[y[ok],x[ok]]=1
 mask=cv2.dilate(mask,np.ones((7,7),np.uint8))>0
 ray=rays@R[i].T;nr=remap(N[i][0],u,v);tex=remap(N[i][1],u,v)
 cost=np.empty((len(levels),H,W),np.float32)
 for k,d in enumerate(levels):
  X=C[i]+ray*d;errs=[]
  for j,q in enumerate(Q):
   x,y,_=projection(X,j);valid=remap(q['mask'].astype(np.uint8),(x-1024)/2,(y-320)/2,cv2.INTER_NEAREST)>0
   diff=cv2.boxFilter(np.minimum(abs(remap(N[j][0],x,y)-nr),2),-1,(5,5));errs.append(np.where(valid,diff,3))
  er=np.sort(np.array(errs),axis=0);cost[k]=.4*er[0]+.6*er[1]
 ix=cost.argmin(0);best=np.take_along_axis(cost,ix[None],0)[0];second=np.min(np.where(abs(np.arange(len(levels))[:,None,None]-ix)>5,cost,np.inf),axis=0);dep=levels[ix];med=median_filter(dep,5)
 raw=mask&(ix>0)&(ix<len(levels)-1)&(best<.8)&(second-best>.05)&(tex>.018)&(abs(dep-med)<.12*med)
 X=C[i]+ray*dep[...,None];agree=np.zeros((H,W),np.int8)
 for j,q in enumerate(Q):
  x,y,dist=projection(X,j);x=(x-1024)/2;y=(y-320)/2
  valid=remap(q['valid'].astype(np.uint8),x,y,cv2.INTER_NEAREST)>0
  od=remap(q['depth'],x,y,cv2.INTER_NEAREST);agree+=valid&(abs(od-dist)<np.maximum(2.5,.09*dist))
 valid=raw&(agree>=1)&(X[...,1]>.2);_,labels,st,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8));valid=(labels>0)&(st[labels,cv2.CC_STAT_AREA]>=8)
 row={'capture':poses[i]['id'],'selectedPixels':int(mask.sum()),'supportedPixels':int(valid.sum()),'supportFraction':float(valid.sum()/mask.sum()),'bothOtherViews':int((valid&(agree>=2)).sum()),'medianDepthM':float(np.median(dep[valid]))}
 print(row,flush=True);rows.append(row);np.savez_compressed(a.out/f'dense-{i-3}.npz',depth=dep,valid=valid,world=X,rgb=imgs[i][320:540,1024:2048],u=u,v=v,pose=C[i],mask=mask)
(a.out/'metrics.json').write_text(json.dumps({'source':'andreymaznyak / Mapillary CC BY-SA 4.0','views':rows,'limits':'New reference images matched against three anchor images, with previous depth agreement. The reference masks are derived by reprojecting existing measured points and dilating by three grid cells, not exhaustive static segmentation.'},indent=2)+'\n')
