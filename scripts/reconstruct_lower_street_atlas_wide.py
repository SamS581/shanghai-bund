"""Shared lower-west street texture from actual training panoramas projected
to the independently estimated lower terrace plane, requiring multiple
ground-labeled observations and nearby measured 3D support. Unknown masked."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(1)
m=json.load(open('accepted238-manifest.json'));profile=json.load(open('west-border-profile.json'))['nodes'];pose=json.load(open('capture/poses.json'))['poses'];g=m['pavement'];path=np.array(sorted(m['splat']['routePointsM'],key=lambda a:a[2]));step=.25;zmin=float(path[0,2]);zmax=float(path[-1,2]);Z=np.arange(zmin,zmax+step,step);DX=np.arange(-24,-1.64+step,step);dx,z=np.meshgrid(DX,Z);x=np.interp(z,path[:,2],path[:,0])+np.interp(z,[a['zM'] for a in profile],[a['smoothOffsetM'] for a in profile])-.45+dx
def gy(x,z):
 A,B,C=g['planeYXZ'];y=A*x+B*z+C
 for b in g['planeBands']:
  A,B,C=b['planeYXZ'];l,h=b['blendZ'];w=np.clip((z-l)/(h-l),0,1);w=w*w*(3-2*w);y=(1-w)*y+w*(A*x+B*z+C)
 return y
drop=np.interp(z,[a['zM'] for a in profile],[a['smoothDropM'] for a in profile]);y=gy(x,z)-drop-.18
P=np.stack([x,y,z],-1).astype(np.float32);A=np.load('west-static-samples.npy');ss=A[(np.isin(A[:,5],[0,1]))&(A[:,4]<-.65)&(A[:,4]>-8)&(A[:,7]>=1),:3];print('lower ground depth records',len(ss),flush=True);tree=cKDTree(ss);d=tree.query(P.reshape(-1,3),workers=4)[0].reshape(z.shape);support=d<1.8
# retain up to five closest distinct views per cell. Ground semantic masks
# exclude all known vertical, vegetation, sky and moving-object labels.
K=5;dist=np.full((*z.shape,K),np.inf,np.float32);colors=np.zeros((*z.shape,K,3),np.uint8)
def sample(q,rows):
 id=q['id'];R=np.asarray(q['rotationCameraToWorld']);C=np.asarray(q['cameraLocalM']);v=P[rows]-C;r=v@R;norm=np.linalg.norm(r,axis=-1)
 l=np.asarray(Image.open('capture/'+q['role']+'/'+id+'-labels.png'));u=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi)*l.shape[1]/(2*np.pi)-.5).astype(np.float32);t=((.5-np.arcsin(np.clip(r[...,1]/norm,-1,1))/np.pi)*l.shape[0]-.5).astype(np.float32);lab=cv2.remap(l,u,t,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);valid=np.isin(lab,[0,1])&(v[...,0]<-2)&(v[...,1]<-.05)&(norm<65)&(norm>3)
 im=np.asarray(Image.open('full-originals/'+id+'.jpg'));u=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi)*im.shape[1]/(2*np.pi)-.5).astype(np.float32);t=((.5-np.arcsin(np.clip(r[...,1]/norm,-1,1))/np.pi)*im.shape[0]-.5).astype(np.float32);rgb=cv2.remap(im,u,t,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);return rgb,valid,norm
for q in [p for p in pose if p['role']=='train']:
 rows=np.flatnonzero(abs(Z-q['cameraLocalM'][2])<26); 
 if not len(rows):continue
 rgb,valid,norm=sample(q,rows);valid&=(d[rows]<4.5);oldD=dist[rows];oldC=colors[rows];idx=np.argmax(oldD,axis=-1);yy,xx=np.indices(idx.shape);ok=valid&(norm<oldD[yy,xx,idx]);oldD[yy[ok],xx[ok],idx[ok]]=norm[ok];oldC[yy[ok],xx[ok],idx[ok]]=rgb[ok];dist[rows]=oldD;colors[rows]=oldC
 counts=np.isfinite(dist).sum(-1)
print('potential support',int((counts>=2).sum()),flush=True)
A=np.ma.array(colors.astype(float),mask=np.broadcast_to(~np.isfinite(dist)[...,None],colors.shape));med=np.ma.median(A,axis=2).filled(0);err=np.abs(colors-med[:,:,None,:]).mean(-1);agree=np.sum(np.isfinite(dist)&(err<24),axis=-1);observed=(counts>=2)&(agree>=2)&support;inferred=(~observed)&(counts>=3)&(agree>=3)&(d<4.5);covered=observed|inferred
nearest=colors[np.arange(z.shape[0])[:,None],np.arange(z.shape[1])[None,:],np.argmin(dist,axis=-1)].astype(float)
img=np.uint8(np.clip(med,0,255));alpha=np.uint8(covered)*255;Image.fromarray(np.dstack([img,alpha]),'RGBA').save('lower-street-atlas-wide.webp',quality=94,method=2)
# Evaluate at identical world cells in all whole-photo holdout source views.
rows=[]
for q in [p for p in pose if p['role']=='holdout']:
 ii=np.flatnonzero(abs(Z-q['cameraLocalM'][2])<26)
 if not len(ii):continue
 rgb,valid,norm=sample(q,ii);common=valid&covered[ii]
 if common.sum()<30:continue
 rows.append({'id':q['id'],'supportedCells':int(common.sum()),'nearestMAE':float(np.abs(rgb-nearest[ii])[common].mean()/255),'consensusMAE':float(np.abs(rgb-med[ii])[common].mean()/255)})
print('metrics',len(rows),np.mean([r['nearestMAE'] for r in rows]),np.mean([r['consensusMAE'] for r in rows]),flush=True)
json.dump({'source':'Mapillary training-only real lower street colors and cross-supported static depth','file':'lower-street-atlas-wide.webp','zRangeM':[float(Z[0]),float(Z[-1])],'offsetRangeM':[float(DX[0]),float(DX[-1])],'stepM':step,'observedM2':float(observed.sum()*step**2),'observedCells':int(observed.sum()),'inferredCells':int(inferred.sum()),'inferredM2':float(inferred.sum()*step**2),'evaluations':rows,'limits':'Ground-plane positions are inferred, restricted by 1.8m proximity to measured lower-ground samples. Inferred additional coverage within 4.5m of measured samples and at least three consistent training ground rays; separately identified. No unobserved cells filled; fallback geometry remains an estimate.'},open('lower-street-atlas-wide.json','w'),indent=2)
