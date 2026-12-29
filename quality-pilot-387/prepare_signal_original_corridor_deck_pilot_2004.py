"""Prepare a 40 m original shoreline physical deck pilot from source-ground
planes, measured riverside fence/pole clusters and source-semantic ground
orthoprojection. Training images only; preserve unobserved holes and label
inferred side/rail dimensions. No source holdout pixels enter preparation."""
import json,zipfile,io,numpy as np,warnings
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter1d,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');D=json.loads(Z.read('poses.json'));P=D['poses'];F=json.load(open(R/'original-corridor-ground-section-fits-private.json'))['sections'];L=json.load(open(R/'original-corridor-rail-clusters-private.json'));sel=[q for q in F if q['poseRow'] in (6,12,18)];rails=[q for q in L if q['row'] in (6,12,18)];assert len(sel)==len(rails)==3
C=np.array([q['cameraLocalM']for q in P])[:,[0,2,1]]*[1,-1,1];st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=-1))];s0=sel[0]['station'];s1=sel[-1]['station'];length=s1-s0;stations=np.array([q['station']for q in sel]);centerZ=np.array([q['plane'][2]for q in sel]);crossSlope=np.array([q['plane'][1]for q in sel]);edge=np.array([q['sideM']for q in rails])-.28
# Source-ground support extends to ~+9-10 m at these three sections.
# Conservative pilot landward limit +9 m; the source depth supports this region.
land=9.0
def route(s):
 x=np.interp(s,st,C[:,0]);y=np.interp(s,st,C[:,1]);d=1.5;dx=np.interp(np.minimum(s+d,st[-1]),st,C[:,0])-np.interp(np.maximum(s-d,0),st,C[:,0]);dy=np.interp(np.minimum(s+d,st[-1]),st,C[:,1])-np.interp(np.maximum(s-d,0),st,C[:,1]);n=np.maximum(np.hypot(dx,dy),1e-8);u=np.stack([-dy/n,dx/n],-1);c=np.stack([x,y],-1);z=np.interp(s,stations,centerZ);slope=np.interp(s,stations,crossSlope);left=np.interp(s,stations,edge)
 return c,u,z,slope,left
# 0.05 m native source-texture atlas. Use actual corrected source-ground plane
# and a per-station normalized lateral coordinate so curves do not stretch UVs.
nx=int(np.ceil(length/.05));ny=300;xs=s0+(np.arange(nx)+.5)/nx*length;ys=(np.arange(ny)+.5)/ny
S,Y=np.meshgrid(xs,ys);c,u,z,slope,left=route(S);side=left+Y*(land-left);XY=c+side[...,None]*u;H=z+side*slope;W=np.stack([XY[...,0],H,-XY[...,1]],-1)
ids=[j for j,q in enumerate(P) if q['role']=='train' and s0-28<=st[j]<=s1+28];assert len(ids)>8
# Process in small along strips to bound memory. Training imagery is not
# flattened over unsupported/occluded regions; mask remains explicit.
tex=np.zeros((ny,nx,3),np.float32);mask=np.zeros((ny,nx),np.float32);count=np.zeros((ny,nx),np.uint8)
for l in range(0,nx,100):
 r=min(l+100,nx);a=[];valids=[];distances=[];W0=W[:,l:r];smed=float(np.mean(xs[l:r]));near=sorted(ids,key=lambda i:abs(st[i]-smed))[:9]
 for j in near:
  q=P[j];i=q['id'];assert q['role']=='train';im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-rgb.webp'))).convert('RGB')).astype(np.float32)/255;labels=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))));dd=np.load(io.BytesIO(Z.read(f'depth/{i}.npz')));dh,dw=map(int,dd['shape']);dep=np.full(dh*dw,np.nan,np.float32);dep[dd['index'][dd['agree']>=2]]=dd['depth'][dd['agree']>=2];dep=dep.reshape(dh,dw)
  ray=W0-np.asarray(q['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);local=ray@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-local[...,0],local[...,2]);e=np.arcsin(np.clip(local[...,1],-1,1));uv=np.stack([theta/(2*np.pi)+.5,.5-e/np.pi],-1);h,w=im.shape[:2];x=uv[...,0]*w-.5;y=np.clip(uv[...,1]*h-.5,0,h-1);col=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False) for k in range(3)],-1)
  lh,lw=labels.shape;lx=np.minimum((uv[...,0]%1)*lw,lw-1).astype(int);ly=np.clip(uv[...,1]*lh,0,lh-1).astype(int);sem=labels[ly,lx];dx=np.minimum((uv[...,0]%1)*dw,dw-1).astype(int);dy=np.clip(uv[...,1]*dh,0,dh-1).astype(int);nearD=dep[dy,dx];occ=np.isfinite(nearD)&(nearD<dist-.7);lum=col.mean(-1);chrom=col.max(-1)-col.min(-1)
  valid=(dist>2.5)&(dist<29)&(ray[...,1]<-.12)&np.isin(sem,(0,1))&(~occ)&(lum>.17)&(lum<.87)&(chrom<.22);a.append(col);valids.append(valid);distances.append(dist)
 A=np.stack(a);V=np.stack(valids);dist=np.stack(distances)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(V[...,None],A,np.nan),axis=0)
 diff=np.mean(abs(A-med),-1);ok=V&(diff<.055);n=ok.sum(0);good=n>=3;nearest=np.argmin(np.where(ok,dist+30*diff,np.inf),axis=0);best=np.take_along_axis(A,nearest[None,...,None],axis=0)[0];tex[:,l:r]=np.where(good[...,None],best,0);mask[:,l:r]=good;count[:,l:r]=n
 print('strip',l,r,'supported',int(good.sum()),flush=True)
fallback=np.median(tex[mask>.5],axis=0);tex[mask<.5]=fallback;soft=gaussian_filter(mask,1.3)*mask
Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/'original-corridor-deck-pilot-source-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(np.clip(soft*255,0,255))).save(R/'original-corridor-deck-pilot-source-mask-private.png')
# Fixed physical deck mesh, 0.5 m longitudinal and ~0.5 m transverse step.
ss=np.linspace(s0,s1,int(np.ceil(length/.5))+1);yy=np.linspace(0,1,31);S,Y=np.meshgrid(ss,yy,indexing='ij');c,u,z,slope,left=route(S);side=left+Y*(land-left);XY=c+side[...,None]*u;H=z+side*slope;V=np.concatenate([XY,H[...,None]],-1);n,m=V.shape[:2];faces=[]
for i in range(n-1):
 for j in range(m-1):faces.append([i*m+j,i*m+j+1,(i+1)*m+j+1,(i+1)*m+j])
uv=np.stack([(S-s0)/length,1-Y],-1);metric=np.stack([S-s0,side-left],-1);centerline=route(ss);c,u,z,slope,left=centerline;railSide=left+.28;rail=np.c_[c+railSide[:,None]*u,z+railSide*slope];shore=np.c_[c+left[:,None]*u,z+left*slope];landedge=np.c_[c+land*u,z+land*slope]
out=dict(stationStart=s0,stationEnd=s1,lengthM=length,measuredSections=len(sel),vertices=V.reshape((-1,3)).tolist(),faces=faces,uv=uv.reshape((-1,2)).tolist(),metricUV=metric.reshape((-1,2)).tolist(),rail=rail.tolist(),shore=shore.tolist(),landedge=landedge.tolist(),sourceTrainingViewCount=len(ids),atlasPixels=[nx,ny],supportedTexels=int(mask.sum()),supportedFraction=float(mask.mean()),supportedAreaM2=float(mask.mean()*length*(land-edge.mean())),fallbackRGB=fallback.tolist(),railLateralMeasurements=3,railProfileInferred=True,limits='40 m pilot geometry from three local measured source ground and fence/pole constraints; side width and rail dimensions bounded inferred geometry. Photo diffuse appearance approximate, not light-independent reflectance. No independent holdout used for fit.')
(R/'original-corridor-deck-pilot-private.json').write_text(json.dumps(out,separators=(',',':')))
pic=Image.fromarray(np.uint8(np.clip(np.where(mask[...,None]>.5,tex,.07)*255,0,255)));pic.resize((960,360)).save(R/'original-corridor-deck-pilot-atlas-review-private.jpg',quality=93)
print({k:v for k,v in out.items()if k not in ('vertices','faces','uv','metricUV','rail','shore','landedge')},flush=True)
