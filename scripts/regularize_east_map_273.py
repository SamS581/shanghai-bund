"""Use OSM building front-face geometry as a deliberately approximate
depth regularizer. Existing photograph silhouette and actual source colors
are unchanged. Only snap prior surface depths when map geometry independently
agrees within a conservative range. No holdout camera/color participates."""
import json,struct,cv2,numpy as np
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
root=Path('east-surfaces-v3');out=Path('east-map-273');out.mkdir(exist_ok=True)
m=json.load(open('east-silhouette-v4/east-photo-manifest.json'));O=np.array(m['origin']);N=512
osm=json.load(open('bund-progress/data/bund-osm.json'))['east']
extra=[q for q in json.load(open('bund-progress/data/overture-context.json'))['context'] if q.get('bank')=='east']
# OSM dataset already contains the main buildings; use additional context only
# away from the footprints (do not duplicate the exact same object).
centers=np.array([np.mean(q['ring'],axis=0) for q in osm]);faces=[]
for q in osm+extra:
 RING=np.array(q['ring'],dtype=np.float32)
 if q in extra and np.min(np.linalg.norm(centers-RING.mean(0),axis=1))<20:continue
 h=float(q.get('height',12));y0=-5.6;y1=y0+h
 if h<5 or h>680 or len(RING)<3:continue
 for a,b in zip(RING,np.roll(RING,-1,axis=0)):
  if np.linalg.norm(a-b)<.3:continue
  faces.append(np.array([[a[0],y0,a[1]],[b[0],y0,b[1]],[a[0],y1,a[1]],[b[0],y1,b[1]]],np.float32))
F=np.stack(faces);rows=[]
def raster(C,R,K):
 f=K[0]*N;cx=K[2]*N-.5;cy=K[3]*N-.5;fy=K[1]*N
 verts=(F-C)@R.T;buffer=np.full((N,N),np.inf,np.float32)
 for v in verts:
  if np.min(v[:,2])<100:continue
  u=v[:,0]/v[:,2]*f+cx;w=v[:,1]/v[:,2]*fy+cy
  x0=max(0,int(np.floor(u.min())));x1=min(N-1,int(np.ceil(u.max())));y0=max(0,int(np.floor(w.min())));y1=min(N-1,int(np.ceil(w.max())))
  if x1<x0 or y1<y0:continue
  for ix in [[0,1,2],[1,2,3]]:
   x=u[ix];y=w[ix];z=v[ix,2];xx,yy=np.meshgrid(np.arange(x0,x1+1),np.arange(y0,y1+1));den=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2])
   if abs(den)<1e-6:continue
   a=((y[1]-y[2])*(xx-x[2])+(x[2]-x[1])*(yy-y[2]))/den;b=((y[2]-y[0])*(xx-x[2])+(x[0]-x[2])*(yy-y[2]))/den;c=1-a-b;hit=(a>=0)&(b>=0)&(c>=0)
   zpix=1/np.maximum(a/z[0]+b/z[1]+c/z[2],1e-4);buf=buffer[y0:y1+1,x0:x1+1];buf[hit]=np.minimum(buf[hit],zpix[hit])
 return buffer
for q in m['sources']:
 id=q['id'];C=np.array(q['cameraWorldM']);R=np.asarray(q['rotationWorldToCamera']);K=q['intrinsicsNormalized']
 im=np.asarray(Image.open(root/q['depthFile']).convert('RGBA'));D=(im[:,:,0].astype(np.float32)*256+im[:,:,1])*2400/65535;valid=im[:,:,3]>204
 # Only prior silhouette support; actual native alpha clipping is unchanged.
 alpha=np.asarray(Image.open(Path('east-silhouette-v4')/q['colorFile']).convert('RGBA'))[:,:,3];A=cv2.resize(alpha,(N,N),interpolation=cv2.INTER_AREA)>180
 P=raster(C,R,K);both=valid&A&np.isfinite(P);reld=np.abs(P-D)/np.maximum(D,1);agree=both&(reld<.09)
 # Require contiguous support; map estimates do not create unsupported sky.
 coherent=cv2.boxFilter(np.float32(agree),-1,(5,5))>.57;use=agree&coherent
 Dnew=D.copy();Dnew[use]=.80*P[use]+.20*D[use];U=np.arange(0,N,2);Y,X=np.meshgrid(U,U,indexing='ij');d=Dnew[Y,X];ok=valid[Y,X];ray=np.stack([((X+.5)/N-K[2])/K[0],((Y+.5)/N-K[3])/K[1],np.ones_like(d)],-1)@R
 xyz=ray*d[...,None]+C-O;ids=np.arange(len(U)**2).reshape(len(U),len(U));tri=np.concatenate([np.stack([ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]],-1).reshape(-1,3),np.stack([ids[:-1,1:],ids[1:,:-1],ids[1:,1:]],-1).reshape(-1,3)]);dep=d.ravel()[tri];tri=tri[ok.ravel()[tri].all(1)&(dep.max(1)-dep.min(1)<np.maximum(30,dep.mean(1)*.14))]
 used=np.unique(tri);lut=np.full(d.size,-1,np.int32);lut[used]=np.arange(len(used));tri=lut[tri].astype('<u4');mfile=f'east-map-{id}.bin';df=f'east-map-{id}-depth.png'
 with open(out/mfile,'wb') as f:f.write(struct.pack('<II',len(used),tri.size));f.write(xyz.reshape(-1,3)[used].astype('<f4').tobytes());f.write(tri.tobytes())
 depth16=np.rint(np.clip(Dnew/2400,0,1)*65535).astype(np.uint16);pack=im.copy();pack[:,:,0]=(depth16>>8).astype(np.uint8);pack[:,:,1]=(depth16&255).astype(np.uint8);Image.fromarray(pack).save(out/df,compress_level=4)
 row=dict(q);row.update(meshFile=mfile,depthFile=df,triangles=len(tri),mapConstrainedPixels=int(use.sum()),mapOverlapPixels=int(both.sum()),photoSupportedPixels=int((A&valid).sum()),mapMedianPriorRelativeError=float(np.median(reld[both])) if both.any() else None);rows.append(row);print(id,row['mapConstrainedPixels'],row['mapOverlapPixels'],row['photoSupportedPixels'],flush=True)
m['sources']=rows;m['photoDepthBias']=.085;m['limits']+=' OSM footprint face depth is an inferred regularization, only where the existing learned depth agrees within 9%, with original photo silhouette unchanged.';json.dump(m,open(out/'manifest.json','w'),indent=2)
rep={'source':'OSM ODbL + original Mapillary CC BY-SA4.0 source image silhouettes, existing learned depth','sources':len(rows),'facesInMap':len(F),'constrained':sum(q['mapConstrainedPixels'] for q in rows),'overlap':sum(q['mapOverlapPixels'] for q in rows),'supported':sum(q['photoSupportedPixels'] for q in rows),'triangles':sum(q['triangles'] for q in rows),'limits':m['limits']};json.dump(rep,open(out/'report.json','w'),indent=2);print(rep,flush=True)
