"""Prepare fourth original corridor deck from qualified ground sections and sparse rail clusters. Bake a full-context source-supported
ground atlas on the corrected physical mesh, preserving holes.
"""
import json,numpy as np,zipfile,io,warnings
from functools import lru_cache
from pathlib import Path
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.ndimage import map_coordinates,gaussian_filter
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-deck-context-pilot-private.json'));
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C=np.array([q['cameraLocalM'] for q in poses]);cs=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,[0,2]],axis=0),axis=-1))]
# Neighbor third-region has directly qualified ground sections;
# connect it exactly to existing refined pilot's final cross-section.
Q=json.load(open(R/'original-corridor-third-refined-deck-private.json'));G=json.load(open(R/'original-corridor-ground-section-fits-private.json'))['sections'];L=json.load(open(R/'original-corridor-rail-clusters-private.json'));sel=[q for q in G if 84<=q['poseRow']<=111];rails=[q for q in L if 84<=q['row']<=111];assert len(sel)>=8 and len(rails)>=3
s0=Q['stationEnd'];s1=sel[-1]['station'];ss=np.linspace(s0,s1,int(np.ceil((s1-s0)/.4))+1);C0=C[:,[0,2,1]]*[1,-1,1]
stations=np.asarray([q['station']for q in sel]);centerZ=np.asarray([q['plane'][2]for q in sel]);crossSlope=np.asarray([q['plane'][1]for q in sel]);railStations=np.asarray([q['station']for q in rails]);railSide=np.asarray([q['sideM']for q in rails])
S,Y=np.meshgrid(ss,np.linspace(0,1,31),indexing='ij')
x=np.interp(ss,cs,C0[:,0]);y=np.interp(ss,cs,C0[:,1]);d=1.5;dx=np.interp(ss+d,cs,C0[:,0])-np.interp(ss-d,cs,C0[:,0]);dy=np.interp(ss+d,cs,C0[:,1])-np.interp(ss-d,cs,C0[:,1]);n=np.maximum(np.hypot(dx,dy),1.e-8);u=np.stack([-dy/n,dx/n],-1);c=np.column_stack([x,y]);z=np.interp(ss,stations,centerZ);slope=np.interp(ss,stations,crossSlope);left=np.interp(ss,railStations,railSide)-.28
# Conservative native context width. Source-backed hedge is not yet fitted
# on this next region. Width kept at least 7m from camera, max 9m inferred.
right=np.interp(ss,stations,[max(7.,min(9.,q['right']+2.))for q in sel]);side=left[:,None]+Y*(right-left)[:,None];XY=c[:,None,:]+side[...,None]*u[:,None,:];V=np.concatenate([XY,(z[:,None]+side*slope[:,None])[...,None]],-1);rail=np.c_[c+(left+.28)[:,None]*u,z+(left+.28)*slope];shore=V[:,0,:];land=V[:,-1,:]
# Exact match to the refined deck edge; smoothly transition for first 5m.
old=np.asarray(Q['vertices']).reshape(-1,31,3)[-1];blend=np.clip(1-(ss-s0)/5.,0,1);V+=blend[:,None,None]*(old-V[0])[None,:,:];rail+=blend[:,None]*(np.asarray(Q['rail'])[-1]-rail[0]);shore=V[:,0,:];land=V[:,-1,:];v=V;assert np.max(abs(v[0]-old))<1e-8;faces=[]
for i in range(len(ss)-1):
 for j in range(30):faces.append([i*31+j,i*31+j+1,(i+1)*31+j+1,(i+1)*31+j])
uv=np.stack([(S-s0)/(s1-s0),1-Y],-1);metric=np.stack([S-s0,Y*np.linalg.norm(land[:,:2]-shore[:,:2],axis=1)[:,None]],-1)
D=dict(stationStart=s0,stationEnd=s1,physicalContextLengthM=s1-s0,geometrySections=len(sel),railLateralMeasurements=len(rails),faces=faces,landedge=land.tolist())
nx=int(np.ceil((ss[-1]-ss[0])/.05));ny=300;xs=ss[0]+(np.arange(nx)+.5)/nx*(ss[-1]-ss[0]);ys=(np.arange(ny)+.5)/ny
S,Y=np.meshgrid(xs,ys);f=RegularGridInterpolator((ss,np.linspace(0,1,31)),v,bounds_error=False,fill_value=None);Wb=f(np.stack([S,Y],-1));W=Wb[..., [0,2,1]]*[1,1,-1]
ids=[j for j,q in enumerate(poses) if q['role']=='train' and ss[0]-28<=cs[j]<=ss[-1]+28]
tex=np.zeros((ny,nx,3),np.float32);mask=np.zeros((ny,nx),np.float32)
@lru_cache(maxsize=10)
def source(j):
 q=poses[j];i=q['id'];assert q['role']=='train';im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-rgb.webp'))).convert('RGB')).astype(np.float32)/255;labels=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))));dd=np.load(io.BytesIO(Z.read(f'depth/{i}.npz')));dh,dw=map(int,dd['shape']);dep=np.full(dh*dw,np.nan,np.float32);dep[dd['index'][dd['agree']>=2]]=dd['depth'][dd['agree']>=2];return q,im,labels,dep.reshape(dh,dw),dh,dw

for l in range(0,nx,100):
 r=min(l+100,nx);cols=[];valids=[];distances=[];W0=W[:,l:r];smed=float(np.mean(xs[l:r]));near=sorted(ids,key=lambda i:abs(cs[i]-smed))[:9]
 for j in near:
  q,im,labels,dep,dh,dw=source(j)
  ray=W0-np.asarray(q['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);local=ray@np.asarray(q['rotationCameraToWorld']);theta=np.arctan2(-local[...,0],local[...,2]);e=np.arcsin(np.clip(local[...,1],-1,1));uvs=np.stack([theta/(2*np.pi)+.5,.5-e/np.pi],-1);h,w=im.shape[:2];x=uvs[...,0]*w-.5;y=np.clip(uvs[...,1]*h-.5,0,h-1);col=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap',prefilter=False) for k in range(3)],-1)
  lh,lw=labels.shape;lx=np.minimum((uvs[...,0]%1)*lw,lw-1).astype(int);ly=np.clip(uvs[...,1]*lh,0,lh-1).astype(int);sem=labels[ly,lx];dx=np.minimum((uvs[...,0]%1)*dw,dw-1).astype(int);dy=np.clip(uvs[...,1]*dh,0,dh-1).astype(int);nearD=dep[dy,dx];occ=np.isfinite(nearD)&(nearD<dist-.7);lum=col.mean(-1);chrom=col.max(-1)-col.min(-1)
  valid=(dist>2.5)&(dist<29)&(ray[...,1]<-.12)&np.isin(sem,(0,1))&(~occ)&(lum>.17)&(lum<.87)&(chrom<.22);cols.append(col);valids.append(valid);distances.append(dist)
 T=np.stack(cols);Q=np.stack(valids);dist=np.stack(distances)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],T,np.nan),axis=0)
 diff=np.mean(abs(T-med),-1);ok=Q&(diff<.055);good=ok.sum(0)>=3;nearest=np.argmin(np.where(ok,dist+30*diff,np.inf),axis=0);best=np.take_along_axis(T,nearest[None,...,None],axis=0)[0];tex[:,l:r]=np.where(good[...,None],best,0);mask[:,l:r]=good
 print('strip',l,r,'supported',int(good.sum()),flush=True)
fallback=np.median(tex[mask>.5],axis=0);tex[mask<.5]=fallback;soft=gaussian_filter(mask,1.3)*mask
Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/'original-corridor-fourth-deck-source-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(np.clip(soft*255,0,255))).save(R/'original-corridor-fourth-deck-source-mask-private.png')
span=np.linalg.norm(land[:,:2]-shore[:,:2],axis=1);area=float(np.sum(mask.mean(0)*np.interp(xs,ss,span))*(ss[-1]-ss[0])/nx)
D.update(vertices=v.reshape(-1,3).tolist(),rail=rail.tolist(),shore=shore.tolist(),uv=uv.reshape(-1,2).tolist(),metricUV=metric.reshape(-1,2).tolist(),atlasPixels=[nx,ny],supportedTexels=int(mask.sum()),supportedFraction=float(mask.mean()),supportedAreaM2=area,observedAtlasLengthM=float(ss[-1]-ss[0]),sourceTrainingViewCount=len(ids),limits='Adjacent fourth-region source-supported ground sections, sparse five-location rail clusters. Exact previous regional seam; rail shape and width between clusters inferred, not a fully measured edge. Native source atlas masks unknowns. No holdout used.')
(R/'original-corridor-fourth-deck-private.json').write_text(json.dumps(D,separators=(',',':')));print('full refined deck',D['supportedTexels'],D['supportedFraction'],D['supportedAreaM2'],flush=True)
