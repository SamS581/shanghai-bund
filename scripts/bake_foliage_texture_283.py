"""Training-only photographic texture on the bounded foliage backing.
Per-triangle atlas, two-view semantic/color/depth agreement, alpha unknowns.
The voxel surface is a regularized estimate, not a scanned leaf mesh.
"""
import json,struct,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(1)
out=Path('foliage-photo-283');out.mkdir(exist_ok=True);raw=Path('foliage-backing-275/foliage-backing.bin').read_bytes();n,ni=struct.unpack_from('<II',raw);P=np.frombuffer(raw,'<f4',3*n,8).reshape(-1,3);F=np.frombuffer(raw,'<u4',ni,8+24*n).reshape(-1,3);V=P[F];N=len(F);T=8
poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda a:a['cameraLocalM'][2]);Cs=np.array([q['cameraLocalM'] for q in poses],np.float32)
# use four cameras equally spaced along the capture with overlap; avoid choosing
# a single training photo solely for appearance. Entire holdouts excluded.
cent=V.mean(1);dist=np.linalg.norm(cent[:,None,:]-Cs[None,:,:],axis=-1);idx=np.argsort(dist,axis=1)[:,:6];del dist
uv=(np.arange(T,dtype=np.float32)-.5)/(T-2);u,v=np.meshgrid(uv,uv);u=np.clip(u,0,1);v=np.clip(v,0,1);total=np.maximum(1,u+v);u=u/total;v=v/total;w=1-u-v;bc=np.stack([w,u,v],-1);X=np.einsum('hwv,nvc->nhwc',bc,V).astype(np.float32)
sumc=np.zeros((N,T,T,3),np.float32);sum2=sumc.copy();weight=np.zeros((N,T,T),np.float32);count=np.zeros((N,T,T),np.uint8)
def project(q,width,height):
 dist=np.linalg.norm(q,axis=-1)
 x=((np.arctan2(q[...,0],-q[...,2])%(2*np.pi))*width/(2*np.pi)-.5).astype(np.float32)
 y=((.5-np.arcsin(np.clip(q[...,1]/np.maximum(dist,.001),-1,1))/np.pi)*height-.5).astype(np.float32)
 return x,y,dist
def sample(img,u,v,interp):
 shape=u.shape;return cv2.remap(img,u.reshape(-1,T),v.reshape(-1,T),interp,borderMode=cv2.BORDER_WRAP).reshape(*shape,*img.shape[2:])
for ci,q in enumerate(poses):
 ids=np.flatnonzero((idx==ci).any(1));id=q['id']
 if not len(ids):continue
 C=Cs[ci];R=np.asarray(q['rotationCameraToWorld'],np.float32);lab=np.asarray(Image.open('capture/train/'+id+'-labels.png'));rgb=np.asarray(Image.open('full-originals/'+id+'.jpg').convert('RGB'))
 dep=np.load('capture/depth/'+id+'.npz');dh,dw=dep['shape'];depth=np.full((dh,dw),1e6,np.float32);np.minimum.at(depth.ravel(),dep['index'],dep['depth']);depth=cv2.erode(depth,np.ones((3,3),np.uint8))
 for k in range(0,len(ids),300):
  a=ids[k:k+300];W=(X[a]-C)@R
  u0,v0,d=project(W,lab.shape[1],lab.shape[0]);label=sample(lab,u0,v0,cv2.INTER_NEAREST)
  u0,v0,_=project(W,dw,dh);z=sample(depth,u0,v0,cv2.INTER_NEAREST)
  # Existing measured depth may occlude target. Unknown depth can contribute
  # only if another independently captured foliage view agrees with color.
  good=(label==8)&(d>2)&(d<50)&(z>=(d-1.0)*.84)
  u0,v0,_=project(W,rgb.shape[1],rgb.shape[0]);col=sample(rgb,u0,v0,cv2.INTER_LINEAR).astype(np.float32)/255
  wt=np.where(good,1/(2+d)**1.2,0);sumc[a]+=wt[...,None]*col;sum2[a]+=wt[...,None]*col*col;weight[a]+=wt;count[a]+=good
 if ci%12==0:print('cameras',ci,'support',int((count>=2).sum()),flush=True)
mu=sumc/np.maximum(weight[...,None],1e-8);std=np.sqrt(np.maximum(sum2/np.maximum(weight[...,None],1e-8)-mu*mu,0).mean(-1));valid=(count>=2)&(std<.105);print('observed texels',int(valid.sum()),'of',valid.size,flush=True)
# Discard fully unsupported triangles, retaining genuine multi-view pixels
# only. Atlas unknowns stay transparent, RGB zeroed. Filter pad tiles.
keep=valid[:,1:-1,1:-1].sum((1,2))>=6;V=V[keep];mu=mu[keep];valid=valid[keep];M=len(V);cols=512//T*4;rows=int(np.ceil(M/cols));W=cols*T;H=rows*T
atlas=np.zeros((H,W,4),np.uint8);Y,Xi=np.divmod(np.arange(M),cols)
for i in range(M):
 pix=np.dstack([np.uint8(np.clip(mu[i],0,1)*255+.5),np.uint8(valid[i])*255]);atlas[Y[i]*T:(Y[i]+1)*T,Xi[i]*T:(Xi[i]+1)*T]=pix
pos=V.reshape(-1,3).astype('<f4');uvs=np.stack([np.column_stack([(Xi*T+1.5)/W,1-(Y*T+1.5)/H]),np.column_stack([(Xi*T+T-1.5)/W,1-(Y*T+1.5)/H]),np.column_stack([(Xi*T+1.5)/W,1-(Y*T+T-1.5)/H])],axis=1).reshape(-1,2).astype('<f4')
with open(out/'foliage-photo-mesh.bin','wb') as f:f.write(struct.pack('<II',len(pos),M));pos.tofile(f);uvs.tofile(f)
Image.fromarray(atlas).save(out/'foliage-photo-atlas.webp',quality=92,method=3)
rep={'source':'andreymaznyak / Mapillary CC BY-SA 4.0, training-only local depth and texture consensus','file':'foliage-photo-mesh.bin','textureFile':'foliage-photo-atlas.webp','triangleCount':M,'staticSourceTexels':int(valid.sum()),'totalAtlasTexels':int(W*H),'atlasDimensions':[W,H],'limits':'Bounded estimated voxel canopy, texture only where two or more real training photo pixels agree; alpha holes preserved; no holdout used.'};json.dump(rep,open(out/'report.json','w'),indent=2);print(rep)
