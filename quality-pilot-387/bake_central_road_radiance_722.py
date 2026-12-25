"""Training-only native road color on the existing metric mapped mesh.
Triangle rasterization, semantic exclusion and cross-view agreement. This
is photo-supported appearance on mapped geometry, not measured complete
road depth. Tiles keep runtime bounded and unobserved surface transparent."""
import json,sys,warnings,numpy as np,cv2
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');d=p/'central-road-715';spec=json.load(open(d/'existing-road-720-private.json'));E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);zc=float(sys.argv[1]);step=.08;z0=zc-18;z1=zc+18
tri=[]
for row in spec['roadFaces']:
 V=np.array(row['vertsWorldM']);
 for i in range(1,len(V)-1):
  T=V[[0,i,i+1]]
  if T[:,2].max()>=z0 and T[:,2].min()<=z1:tri.append(T)
assert tri
A=np.concatenate(tri);x0=max(float(A[:,0].min()),float(np.interp(z0,E[:,0],E[:,1])-65));x1=min(float(A[:,0].max()),float(np.interp(z1,E[:,0],E[:,1])-10));nx=int(np.ceil((x1-x0)/step));nz=int(np.ceil((z1-z0)/step));assert 0<nx<1800 and 0<nz<900
x1=x0+nx*step;z1=z0+nz*step;X,Z=np.meshgrid(x0+(np.arange(nx,dtype='f4')+.5)*step,z0+(np.arange(nz,dtype='f4')+.5)*step);Y=np.full(X.shape,-np.inf,'f4')
# Rasterize exact physical source triangles into world-XZ atlas.
for T in tri:
 lo=np.floor((T[:,[0,2]].min(0)-[x0,z0])/step).astype(int);hi=np.ceil((T[:,[0,2]].max(0)-[x0,z0])/step).astype(int)+1
 xa,za=np.maximum(lo,0);xb,zb=np.minimum(hi,[nx,nz])
 if xa>=xb or za>=zb:continue
 a,b,c=T[:,[0,2]];M=np.stack([b-a,c-a],axis=1)
 if abs(np.linalg.det(M))<1e-7:continue
 Q=np.stack([X[za:zb,xa:xb],Z[za:zb,xa:xb]],-1);u=(Q-a)@np.linalg.inv(M).T;ok=(u[...,0]>=-1e-5)&(u[...,1]>=-1e-5)&(u.sum(-1)<=1+1e-5);yy=T[0,1]+u[...,0]*(T[1,1]-T[0,1])+u[...,1]*(T[2,1]-T[0,1]);Y[za:zb,xa:xb]=np.where(ok,np.maximum(Y[za:zb,xa:xb],yy),Y[za:zb,xa:xb])
road=np.isfinite(Y);Y=np.where(road,Y,-3.3);P=np.stack([X,Y,Z],-1).astype('f4');poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and z0-55<q['cameraLocalM'][2]<z1+55]
W=np.zeros((nz,nx,5),'f4');RGB=np.zeros((nz,nx,5,3),'f4');diag=[]
def proj(r,w,h):
 norm=np.linalg.norm(r,axis=-1);return ((np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype('f4'),((.5-np.arcsin(np.clip(r[...,1]/np.maximum(norm,1e-5),-1,1))/np.pi)*h-.5).astype('f4')
for q in poses:
 id=q['id'];C=np.array(q['cameraLocalM'],'f4');delta=P-C;dist=np.linalg.norm(delta,axis=-1);r=delta@np.array(q['rotationCameraToWorld'],'f4');inc=np.maximum(0.,-delta[...,1]/np.maximum(dist,1e-5))
 L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));u,v=proj(r,L.shape[1],L.shape[0]);sem=cv2.remap(L,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 dynamic=cv2.remap(cv2.dilate(np.uint8((L>=11)&(L<=18)),np.ones((7,7),'u1')),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 dep=np.load(Path('capture/depth')/(id+'.npz'));h,w=dep['shape'];dd=np.full(h*w,np.inf,'f4');dd[dep['index']]=dep['depth'];dm=cv2.erode(dd.reshape(h,w),np.ones((3,3),'u1'));u,v=proj(r,w,h);dv=cv2.remap(dm,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 valid=road&(sem==0)&(dynamic==0)&(dist<80)&(inc>.045)&(~np.isfinite(dv)|(dv>dist-2.0))
 if valid.sum()<200:continue
 I=np.asarray(Image.open(Path('native-route-train')/(id+'.jpg')).convert('RGB'));u,v=proj(r,I.shape[1],I.shape[0]);rgb=cv2.remap(I,u,v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP).astype('f4')/255
 weight=np.where(valid,inc/(dist**1.5+1),0).astype('f4');slot=W.argmin(-1);rr,cc=np.indices(slot.shape);take=weight>W[rr,cc,slot];i,j=rr[take],cc[take];k=slot[take];W[i,j,k]=weight[take];RGB[i,j,k]=rgb[take];diag.append({'sourceStationM':float(C[2]),'valid':int(valid.sum())})
out=np.zeros((nz,nx,4),'u1');support=0
for k in range(0,nz,64):
 w=W[k:k+64];v=RGB[k:k+64];valid=w>0
 with warnings.catch_warnings():warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid[...,None],v,np.nan),axis=2)
 med=np.nan_to_num(med);agree=valid&(abs(v-med[:,:,None,:]).mean(-1)<.14);n=agree.sum(-1);aw=w*agree;fused=(v*aw[...,None]).sum(2)/np.maximum(aw.sum(2)[...,None],1e-8);mask=n>=3;out[k:k+64,:,:3]=(np.clip(fused,0,1)*255).astype('u1');out[k:k+64,:,3]=mask.astype('u1')*255;support+=int(mask.sum())
folder=d/f'road-atlas-{zc:g}';folder.mkdir(exist_ok=True);Image.fromarray(out).save(folder/'observed-road.png');rep={'stationZ':zc,'boundsXZ':[x0,z0,x1,z1],'texelSizeM':step,'trainingCameras':len(diag),'mappedRoadM2':float(road.sum()*step**2),'corroboratedRoadM2':float(support*step**2),'limits':'Mapped road geometry, actual training-pixel color agreement. Dynamic traffic, ambiguous semantic pixels, source-visible occlusion removed; only three independent compatible samples select. No fabricated fill or actual reflectance claim.'};(folder/'report.json').write_text(json.dumps(rep,indent=2));print(rep)
