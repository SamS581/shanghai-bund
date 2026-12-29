"""Per-triangle foliage appearance atlas on source-supported inferred hull.
Choose an unoccluded, semantic vegetation training photograph with physical
view angle and corroboration, then transfer local high frequency surface
color. Surface position remains inferred; no photos from whole-photo reserves."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-third-canopy-hull-private.npz');V=D['world'];F=D['faces'];RGB=D['color'].astype(np.float32)/255.;P=V[F].mean(1);C0=RGB[F].mean(1);normal=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]);normal/=np.linalg.norm(normal,axis=1,keepdims=True).clip(1e-8)
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];ids=[j for j in range(52,94) if poses[j]['role']=='train'];W=P[:,[0,2,1]]*[1,1,-1]
def project(w,q):
 ray=w-np.asarray(q['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);r=ray@np.asarray(q['rotationCameraToWorld']);return np.stack([np.arctan2(-r[...,0],r[...,2])/(2*np.pi)+.5,.5-np.arcsin(np.clip(r[...,1],-1,1))/np.pi],-1),dist
def load(j):
 q=poses[j];assert q['role']=='train';id=q['id'];im=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-rgb.webp'))).convert('RGB'));label=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));dd=np.load(io.BytesIO(Z.read(f'depth/{id}.npz')));h,w=map(int,dd['shape']);depth=np.full(h*w,np.nan,np.float32);ok=dd['agree']>=2;depth[dd['index'][ok]]=dd['depth'][ok];return q,im,label,depth.reshape(h,w)
def sample(im,uv):
 h,w=im.shape[:2];x=(uv[...,0]*w-.5);y=np.clip(uv[...,1]*h-.5,0,h-1);return np.stack([map_coordinates(im[:,:,i].astype(np.float32)/255,[y,x],order=1,mode='wrap',prefilter=False)for i in range(3)],-1)
def lookup(im,uv):
 h,w=im.shape[:2];return im[np.clip((uv[...,1]*h).astype(int),0,h-1),np.minimum((uv[...,0]%1*w).astype(int),w-1)]
best=np.full(len(P),1e8,np.float32);which=np.full(len(P),-1,np.int16);support=np.zeros(len(P),np.uint8)
for j in ids:
 q,im,label,depth=load(j);uv,dist=project(W,q);sem=lookup(label,uv);dep=lookup(depth,uv);col=sample(im,uv);diff=np.mean(abs(col-C0),-1);cam=np.asarray(q['cameraLocalM'])[[0,2,1]]*[1,-1,1];d=cam-P;d/=np.linalg.norm(d,axis=1,keepdims=True).clip(1e-8);facing=abs((d*normal).sum(1));occ=np.isfinite(dep)&(dep<dist-.65)
 ok=(sem==8)&(~occ)&(dist>4)&(dist<45)&(diff<.105)&(facing>.18)&(col.mean(1)>.018)&(col.mean(1)<.7);support+=ok
 score=dist*.032+diff*13+(1-facing)*.7+np.where(np.isfinite(dep),np.minimum(abs(dep-dist),2)*.12,.24)
 m=ok&(score<best);best[m]=score[m];which[m]=j;print('candidate',j,int(ok.sum()),flush=True)
# No selection from a single view: preserve fallback paint if less than two agree.
good=(support>=2)&(which>=0);which[~good]=-1
T=8;N=int(np.ceil(np.sqrt(len(F))));A=np.zeros((N*T,N*T,3),np.uint8);mask=np.zeros((N*T,N*T),np.uint8)
# Each face packs one guarded triangular cell. Samples outside triangle are
# projected to its boundary, so bilinear filtering has a safe margin.
yy,xx=np.meshgrid(np.arange(T),np.arange(T),indexing='ij');u=np.clip((xx-1)/5,0,1);v=np.clip((yy-1)/5,0,1);den=np.maximum(1,u+v);u/=den;v/=den;bary=np.stack([1-u-v,u,v],-1).reshape(-1,3)
ix=np.arange(len(F));r0=(ix//N)*T;c0=(ix%N)*T
for l in range(0,len(F),5000):
 r=min(l+5000,len(F));fb=np.einsum('tk,nkc->ntc',bary,RGB[F[l:r]]).reshape(-1,T,T,3);rr=r0[l:r,None,None]+yy;cc=c0[l:r,None,None]+xx;A[rr,cc]=np.uint8(np.clip(fb*255,0,255))
for j in ids:
 selected=np.flatnonzero(which==j)
 if len(selected)==0:continue
 q,im,label,depth=load(j)
 for l in range(0,len(selected),2500):
  I=selected[l:l+2500];p=np.einsum('tk,nkc->ntc',bary,V[F[I]]);world=p[...,[0,2,1]]*[1,1,-1];uv,dist=project(world,q);col=sample(im,uv.reshape(-1,2)).reshape(len(I),T*T,3);sem=lookup(label,uv);dep=lookup(depth,uv);ok=(sem==8)&(~(np.isfinite(dep)&(dep<dist-.75)));fb=np.einsum('tk,nkc->ntc',bary,RGB[F[I]]);diff=np.mean(abs(col-fb),-1);ok&=diff<.145
  # Retain native photo texture where source projection is plausible, with
  # small color blend toward corroborated vertex observations to reduce seams.
  result=np.where(ok[...,None],col*.83+fb*.17,fb);rr=r0[I,None,None]+yy;cc=c0[I,None,None]+xx;A[rr,cc]=np.uint8(np.clip(result.reshape(-1,T,T,3)*255,0,255));mask[rr,cc]=np.uint8(ok.reshape(-1,T,T)*255)
 print('baked',j,len(selected),flush=True)
Image.fromarray(A).save(R/'original-corridor-third-canopy-hull-atlas-private.jpg',quality=94,subsampling=0);Image.fromarray(mask).save(R/'original-corridor-third-canopy-hull-atlas-mask-private.png')
out=dict(faces=len(F),selectedMultipleViewFaces=int(good.sum()),photoTexels=int((mask>0).sum()),atlasResolution=[N*T,N*T],tileSize=T,tilesPerSide=N,limits='Photo details on inferred physical foliage hull; source semantic and occlusion gate; face centers require 2 supporting training cameras. Unobserved portions use corroborated vertex colors; exact leaf shapes not measured.')
(R/'original-corridor-third-canopy-hull-atlas-metrics-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True)
