"""Measure static west-side pedestrian-ground evidence below/outside the
upper promenade. Ground elevation is independent stereo, not the raised
pavement plane. Only source sidewalk class 1 allowed; roadway class 0
excluded. Anonymous semantic crowd occupancy, no identity/count inference.
Supports a separate physical-scene fixture/ground validation before use."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387');d=p/'lower-street-crowd-1189';d.mkdir(exist_ok=True);cv2.setNumThreads(1)
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);m=json.load(open('release382/Full-scene/scene-manifest.json'));west=m['westBorder']['nodes'];zn=np.array([q['zM'] for q in west]);off=np.array([q['smoothOffsetM'] for q in west])
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
Z=np.arange(max(E[0,0],zn.min())+1,min(E[-1,0],zn.max())-1,.8);cx=np.interp(Z,E[:,0],E[:,1]);L=cx+np.interp(Z,zn,off);offset=np.arange(1.5,42,.75);X=L[:,None]-offset[None,:]
shape=X.shape;V=np.full((len(poses),*shape),np.nan,'f4');roadV=np.zeros(shape,np.uint16)
def sample_cells(q,l,dp,sel):
 dh,dw=dp['shape'];vi,ui=np.divmod(dp['index'],dw);lon=(ui+.5)/dw*2*np.pi;lat=(.5-(vi+.5)/dh)*np.pi;rr=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1)[sel];P=rr@np.asarray(q['rotationCameraToWorld']).T*dp['depth'][sel,None]+np.asarray(q['cameraLocalM'])
 # Assign to real west-border-following lattice.
 iz=np.rint((P[:,2]-Z[0])/.8).astype(int);vi=(iz>=0)&(iz<len(Z));iz=iz[vi];P=P[vi];ix=np.rint((L[iz]-P[:,0]-offset[0])/.75).astype(int);vi=(ix>=0)&(ix<len(offset));iz=iz[vi];ix=ix[vi];P=P[vi]
 return iz,ix,P[:,1]
for k,q in enumerate(poses):
 sid=q['id'];lab=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));h,w=lab.shape;dp=np.load(Path('capture/depth')/(sid+'.npz'));dh,dw=dp['shape'];vi,ui=np.divmod(dp['index'],dw);cls=lab[np.clip(((vi+.5)/dh*h).astype(int),0,h-1),np.clip(((ui+.5)/dw*w).astype(int),0,w-1)];base=(dp['depth']>2)&(dp['depth']<55)&(dp['agree']>=2)
 for target in (0,1):
  iz,ix,y=sample_cells(q,lab,dp,base&(cls==target));inds=iz*shape[1]+ix
  if len(inds)==0:continue
  order=np.argsort(inds);inds=inds[order];y=y[order];u,st,cnt=np.unique(inds,return_counts=True,return_index=True)
  # per-camera one median per cell; require 2 points to avoid lone bad observations.
  good=cnt>=2;u=u[good];st=st[good];cnt=cnt[good]
  if target==0:roadV.ravel()[u]+=1;continue
  vals=[np.median(y[a:a+b]) for a,b in zip(st,cnt)];V[k].ravel()[u]=vals
 if k%24==0:print('1189 static',k,flush=True)
num=np.sum(np.isfinite(V),axis=0);import warnings
with warnings.catch_warnings():
 warnings.simplefilter('ignore',RuntimeWarning);Y=np.nanmedian(V,axis=0);mad=np.nanmedian(np.abs(V-Y),axis=0)
 # Total 3 independent camera medians, road class must not dominate.
 good=(num>=3)&(mad<.30)&(roadV<=num*.50)&np.isfinite(Y)
# Nearby cells should agree on a ground surface versus isolated person label.
neighbor=np.zeros(shape,np.uint8)
for a,b in [(1,0),(-1,0),(0,1),(0,-1)]:
 shift=np.roll(np.roll(Y,a,axis=0),b,axis=1);qual=np.roll(np.roll(good,a,axis=0),b,axis=1);neighbor+=(qual&(abs(shift-Y)<.30))
good&=neighbor>=2
hit=np.zeros((*shape,3),np.int32);elig=np.zeros_like(hit);views=np.zeros(shape,np.uint16)
for k,q in enumerate(poses):
 C=np.asarray(q['cameraLocalM']);rows=np.flatnonzero(abs(Z-C[2])<50)
 if not len(rows):continue
 zz=np.broadcast_to(Z[rows,None,None],(len(rows),len(offset),3));xx=np.broadcast_to(X[rows,:,None],zz.shape);yy=np.nan_to_num(Y[rows,:,None],nan=-20)+np.array([.60,1.04,1.50])
 P=np.stack([xx,yy,zz],-1);v=P-C;dist=np.linalg.norm(v,axis=-1);r=v@np.asarray(q['rotationCameraToWorld']);u=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(r[...,1]/np.maximum(dist,1e-6),-1,1))/np.pi
 sid=q['id'];lab=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));h,w=lab.shape;cls=lab[np.clip((v*h).astype(int),0,h-1),(u*w).astype(int)%w]
 ok=(dist>4)&(dist<52)&good[rows,:,None]
 # Direct nearer static depth occlusions cannot count as person evidence. Sparse
 # depth pixels are locally conservatively dilated only when label is nonperson.
 dp=np.load(Path('capture/depth')/(sid+'.npz'));dh,dw=dp['shape'];raw=np.full((dh,dw),1e5,'f4');valid=(dp['agree']>=2)&(dp['depth']>1);raw.ravel()[dp['index'][valid]]=dp['depth'][valid];close=cv2.erode(raw,np.ones((3,3),np.uint8));near=close[np.clip((v*dh).astype(int),0,dh-1),(u*dw).astype(int)%dw]
 ok&=((near+1.4>=dist)|np.isin(cls,[11,12]));elig[rows]+=ok;hit[rows]+=ok&np.isin(cls,[11,12]);views[rows]+=np.any(ok,axis=-1)
 if k%24==0:print('1189 semantic',k,flush=True)
occ=hit.sum(-1)/np.maximum(elig.sum(-1),1);occ=gaussian_filter(occ,(1.5,.5),mode='nearest');good&=views>=4
np.savez_compressed(d/'lower-ground-1189-private.npz',Z=Z,X=X,Y=Y,good=good,occupancy=occ,cx=cx,L=L,sidewalkViews=num,roadViews=roadV,semanticViews=views,groundMAD=mad)
pub={'trainingCameras':len(poses),'independentSidewalkCells3Plus':int((num>=3).sum()),'qualifiedCells':int(good.sum()),'qualifiedAreaApproxM2':float(good.sum()*.8*.75),'medianGroundMADmetres':float(np.median(mad[good])) if good.any() else None,'medianIndependentSidewalkViews':float(np.median(num[good])) if good.any() else None,'medianAnonymousCoverage':float(np.median(occ[good])) if good.any() else None,'limits':'Source sidewalk class only, strongly corroborated independent ground point cells, road-class rejection and neighborhood surface agreement. Anonymous semantic coverage not exact count. No navigation or user movement change; requires actual scene sidewalk ray support and comparative renders before placement.'}
(d/'lower-ground-1189-public.json').write_text(json.dumps(pub,indent=2));print(json.dumps(pub,indent=2))
a=np.zeros((*shape,3),np.uint8)+25;cover=np.clip(occ/.40,0,1);a[good]=np.stack([255*cover,190*cover,255*(1-cover)],axis=-1)[good].astype('u1');im=Image.fromarray(a.transpose(1,0,2)).resize((1440,440),Image.Resampling.NEAREST);proof=Image.new('RGB',(1550,490),'#222');proof.paste(im,(95,28));dr=ImageDraw.Draw(proof);dr.text((5,7),'Corroborated lower street sidewalk cells: blue low, orange high anonymous person coverage',fill='white')
for k,o in enumerate(offset):
 if k%7==0:dr.text((4,28+int(k*440/len(offset))),f'{o:.1f}m west',fill='white')
proof.save(d/'lower-ground-1189-proof-private.jpg',quality=92)
