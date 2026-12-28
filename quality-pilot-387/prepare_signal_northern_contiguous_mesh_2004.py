"""Generate a morphology-constrained hypothesis for coherent distant city
facades. Directly matched depth points constrain median depth in narrow
column neighborhoods; fill contiguous source silhouette explicitly as an
inference and retain separate measured count. No reserve pixels."""
import numpy as np,json
from scipy.ndimage import median_filter,gaussian_filter1d,uniform_filter1d
from PIL import Image,ImageDraw
from reconstruct_signal_northern_multiview_surface_2004 import R,C,cs,ims,sky,proj,rays,sample
Q=np.load(R/'northern-wide-multiview-78-private.npz');uv=Q['uv'];measured=Q['crossMask'];z=Q['depth']
h,w=measured.shape;xx=uv[...,0];yy=uv[...,1];src=ims[78][yy,xx]
# Aggregate robust facade distance column by column using only the two
# independently corroborated stereo maps. Values are intentionally stable
# along height, not a reconstruction of individual balconies.
depthcol=np.full(w,np.nan);counts=np.zeros(w,int)
for x in range(w):
 l=max(x-5,0);r=min(x+6,w);v=z[:,l:r][measured[:,l:r]];counts[x]=len(v)
 if len(v)>=9:depthcol[x]=np.median(v)
ok=np.isfinite(depthcol);assert ok.sum()>60
nearest=np.interp(np.arange(w),np.where(ok)[0],depthcol[ok]);nearidx=np.searchsorted(np.where(ok)[0],np.arange(w));known=np.where(ok)[0];nearidx=nearidx.clip(0,len(known)-1);didx=np.minimum(abs(known[nearidx]-np.arange(w)),abs(known[np.maximum(nearidx-1,0)]-np.arange(w)))
depthcol=median_filter(nearest,5);depthcol=gaussian_filter1d(depthcol,1.3)
# Source-only connected roof outline. Require sustained non-sky down to
# the skyline's lower facade band; remove all detached islands and anything
# extending into water. Adjacent columns with unsupported depths are discarded.
base_y=286;solid=(~sky[78][yy,xx])&(src.mean(-1)<.76);mask=np.zeros((h,w),bool)
for x in range(w):
 if not (500<=xx[0,x]<1460) or didx[x]>14:continue
 base=int(np.searchsorted(yy[:,x],base_y))-1
 if base<5 or solid[base-5:base+1,x].sum()<4:continue
 # Starting from bottom, permit only tiny internal gaps in texture.
 top=base;fails=0
 for y in range(base,-1,-1):
  if solid[y,x]:top=y;fails=0
  else:
   fails+=1
   if fails>=3:break
 if base-top>=4:mask[top:base+1,x]=True
# Remove spurious one-column spikes and very narrow components; keep actual
# roof shape and do not fill sky above the outline.
mask &= (uniform_filter1d(mask.astype(float),3,axis=1)>.32)
depth=np.broadcast_to(depthcol,(h,w)).copy();P=C[78]+rays(78,uv)*depth[...,None]
# Cross-view color validation on the *inferred* surface, but only at component
# level so a shadow or mismatched occluder cannot reintroduce pinholes.
agree=np.zeros(mask.shape,int)
for i in [45,52,59,66,70,74,82]:
 xy,d=proj(i,P);im=sample(ims[i],xy);sk=sample(sky[i].astype(np.float32),xy);v=(xy[...,0]>3)&(xy[...,0]<1496)&(xy[...,1]>5)&(xy[...,1]<305)&(d>0)&(sk<.15)
 agree+=v&(np.mean(abs(im-src),-1)<.11)
support=np.sum(mask&(agree>=3),axis=0)/np.maximum(mask.sum(axis=0),1)
mask &= (uniform_filter1d(support,7)>.40)[None,:]
vertices=[];tex=[];verts={};faces=[]
def get(y,x):
 k=y*w+x
 if k not in verts:
  verts[k]=len(vertices);p=P[y,x];vertices.append([float(p[0]),float(-p[2]),float(p[1])]);tex.append([float((uv[y,x,0]+.5)/1500),float(1-(uv[y,x,1]+.5)/600)])
 return verts[k]
for y in range(h-1):
 for x in range(w-1):
  for ids in [((y,x),(y+1,x),(y,x+1)),((y+1,x),(y+1,x+1),(y,x+1))]:
   if not all(mask[k] for k in ids):continue
   zz=np.array([depth[k] for k in ids])
   if np.ptp(zz)/zz.mean()>.12:continue
   faces.append([get(*k) for k in ids])
assert faces
out=dict(vertices=vertices,uv=tex,faces=faces,reference=78,crossMeasured=int(measured.sum()),retainedMeasured=int((mask&measured).sum()),retainedInferred=int((mask&~measured).sum()),supportedPolygonCount=len(faces),sourceAgreementPixels=int((mask&(agree>=3)).sum()),limits='Bounded silhouette-derived distant physical facade depth hypothesis, based on narrow median-column stereo; unmeasured sky silhouette and between-column geometry inferred. Not watertight building model.')
(R/'northern-wide-multiview-contiguous-mesh-private.json').write_text(json.dumps(out,separators=(',',':')))
source=np.uint8(np.clip(src*255,0,255));preview=source.copy();preview[~mask]=(source[~mask]*.22).astype(np.uint8)
im=Image.new('RGB',(1000,220),'#222');d=ImageDraw.Draw(im);im.paste(Image.fromarray(source).resize((500,200)),(0,20));im.paste(Image.fromarray(preview).resize((500,200)),(500,20));d.text((3,4),'Training source',fill='white');d.text((505,4),'Contiguous silhouette-constrained inferred surface',fill='white');im.save(R/'northern-wide-multiview-contiguous-preview-private.jpg',quality=93)
print({k:v for k,v in out.items() if k not in ('vertices','uv','faces')},flush=True)
