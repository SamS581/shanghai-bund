"""Bounded distant city surface from cross-supported independent stereo
depth. Recover connected source-supported near-neighbor pixels only,
not arbitrary panorama projection or held-out pixels."""
import numpy as np,json
from scipy.ndimage import distance_transform_edt,median_filter,uniform_filter,label
from PIL import Image,ImageDraw
from reconstruct_signal_northern_multiview_surface_2004 import R,C,cs,ims,sky,proj,rays,sample
Q=np.load(R/'northern-wide-multiview-78-private.npz');uv=Q['uv'];measured=Q['crossMask'];z=Q['depth']
dist,inds=distance_transform_edt(~measured,return_indices=True)
near=z[tuple(inds)];depth=median_filter(near,3);xx=uv[...,0];yy=uv[...,1];src=ims[78][yy,xx]
# Do not extend over unsupported sky or lower water/foreground. Near-depth
# interpolation bounded to no more than six source pixels from a corroborated
# sample; robust local depth variation rejects jumps between buildings.
nearRegion=(xx>=500)&(xx<1460)&(yy<289)&(~sky[78][yy,xx])&(src.mean(-1)<.70)&(src.max(-1)-src.min(-1)<.24)
candidate=nearRegion&(dist<=3.1)
depth=np.where(measured,z,depth)
P=C[78]+rays(78,uv)*depth[...,None]
agree=np.zeros(measured.shape,int);vals=[]
for i in [45,52,59,66,70,74,82]:
 xy,d=proj(i,P);im=sample(ims[i],xy);sk=sample(sky[i].astype(np.float32),xy);v=(xy[...,0]>3)&(xy[...,0]<1496)&(xy[...,1]>5)&(xy[...,1]<305)&(d>0)&(sk<.15)
 err=np.mean(abs(im-src),-1)
 support=v&(err<.085)
 agree+=support
 vals.append(np.where(v,err,1.))
valid=candidate&(agree>=4)
# Mesh on the calibrated 3D grid; no bridging between discontinuous depths.
h,w=valid.shape
vertices=[];tex=[];verts={};faces=[]
def get(y,x):
 k=y*w+x
 if k not in verts:
  verts[k]=len(vertices);p=P[y,x];vertices.append([float(p[0]),float(-p[2]),float(p[1])]);tex.append([float((uv[y,x,0]+.5)/1500),float(1-(uv[y,x,1]+.5)/600)])
 return verts[k]
for y in range(h-1):
 for x in range(w-1):
  for ids in [((y,x),(y+1,x),(y,x+1)),((y+1,x),(y+1,x+1),(y,x+1))]:
   if not all(valid[k] for k in ids):continue
   zz=np.array([depth[k] for k in ids])
   if np.ptp(zz)/zz.mean()>.045:continue
   if max(np.linalg.norm(P[ids[j]]-P[ids[k]]) for j,k in ((0,1),(1,2),(2,0)))>17.:continue
   faces.append([get(*k) for k in ids])
# Texture built from training 78 native crop; disconnected sky pixels never
# become geometry. Source derivatives remain private.
assert faces, 'no bounded triangles'
out=dict(vertices=vertices,uv=tex,faces=faces,reference=78,crossMeasured=int(measured.sum()),retainedMeasured=int((valid&measured).sum()),retainedInferred=int((valid&~measured).sum()),supportedPolygonCount=len(faces),maxNeighborhoodSourcePixels=6.2,limits='Distant local 3D surface interpolation from stereo; not a complete watertight building model. Retains only source-supported surfaces.')
(R/'northern-wide-multiview-mesh-private.json').write_text(json.dumps(out,separators=(',',':')))
source=np.uint8(np.clip(src*255,0,255));preview=source.copy();preview[~valid]=(source[~valid]*.22).astype(np.uint8)
im=Image.new('RGB',(1000,220),'#222');d=ImageDraw.Draw(im);im.paste(Image.fromarray(source).resize((500,200)),(0,20));im.paste(Image.fromarray(preview).resize((500,200)),(500,20));d.text((3,4),'Training source',fill='white');d.text((505,4),'Bounded supported surface mask',fill='white');im.save(R/'northern-wide-multiview-mesh-preview-private.jpg',quality=93)
print({k:v for k,v in out.items() if k not in ('vertices','uv','faces')},flush=True)
