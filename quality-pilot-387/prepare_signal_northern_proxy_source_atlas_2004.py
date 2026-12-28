"""Per-facade UV atlas from independently corroborated visible training-ray
samples. No inferred unseen source photos; existing color preserved outside
support. Physical geometry and material relief unchanged."""
import numpy as np,json,warnings,math
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,binary_erosion
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'northern-proxy-facade-face-audit-private.json'));Q=np.load(R/'northern-proxy-facade-training-rays-private.npz');faces=Q['face'];P=Q['world'];Rows=Q['rows'];RGB=Q['rgb'];N=32;u,v=np.meshgrid((np.arange(N)+.5)/N,(np.arange(N)+.5)/N);grid=np.stack([u,v],-1).reshape(-1,2);accepted=[]
for j,(k,d) in enumerate(D.items()):
 if d['trainingViewCount']<3 or d['samples']<70:continue
 sel=faces==int(k);xyz=P[sel];row=Rows[sel];rgb=RGB[sel];mn,mx=d['uBounds'];zn,zx=d['zBounds'];uv=np.c_[(xyz@np.array(d['horizontal'])-mn)/(mx-mn),(xyz[:,2]-zn)/(zx-zn)];views=[];distance=[]
 for r in np.unique(row):
  m=row==r
  if m.sum()<8:continue
  dist,ix=cKDTree(uv[m]).query(grid,k=1);valid=dist<.055;colors=rgb[m][ix];views.append(np.where(valid[:,None],colors,np.nan));distance.append(dist)
 if len(views)<3:continue
 A=np.stack(views);__=None
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(A,axis=0);de=np.sqrt(np.nanmean((A-med)**2,-1));good=np.sum(np.isfinite(de)&(de<.065),axis=0)>=3
 good=good.reshape(N,N);good=binary_erosion(good,iterations=1);count=int(good.sum())
 if count<100:continue
 # Need real structure/variation, not a uniform sky-colored face. Reject very
 # bright uniform sky patches and implausible inference from a few rays.
 m=med.reshape(N,N,3);col=np.nanmedian(m[good],axis=0);spread=float(np.median(np.std(m[good],axis=0)))
 if col.mean()>.72 and spread<.045:continue
 tex=np.broadcast_to(col,(N,N,3)).copy();tex[good]=m[good];mask=(np.clip(gaussian_filter(good.astype(float),.8),0,1)*good).astype(float);accepted.append((k,d,tex,mask,count,spread))
assert accepted,('no corroborated physical proxy faces')
# Preserve original material outside measured local mask. Pad each tile by one
# texel to avoid bleeding from adjacent tiles, and flip image V for Blender.
K=math.ceil(math.sqrt(len(accepted)));pad=N+2;size=K*pad;atlas=np.zeros((size,size,3),float);mask=np.zeros((size,size),float);out={}
for j,(k,d,tex,m,n,s) in enumerate(accepted):
 x=j%K*pad;y=j//K*pad;atlas[y:y+pad,x:x+pad]=np.pad(tex[::-1],((1,1),(1,1),(0,0)),mode='edge');mask[y+1:y+N+1,x+1:x+N+1]=m[::-1];out[k]=dict(**d,atlasRect=[(x+1)/size,1-(y+N+1)/size,N/size,N/size],supportedTexels=n,trainingColorSpread=s)
Image.fromarray(np.uint8(np.clip(atlas*255,0,255))).save(R/'northern-proxy-facade-source-atlas-private.png');Image.fromarray(np.uint8(mask*255)).save(R/'northern-proxy-facade-source-mask-private.png');(R/'northern-proxy-facade-source-atlas-private.json').write_text(json.dumps(dict(faces=out,tileSize=N,atlasSize=size,supportedTexels=sum(d['supportedTexels']for d in out.values()),limits='Only source-ray visible and independently corroborated color applied on existing physical mapped faces; unobserved areas and geometry unchanged.'),indent=2));print('qualified faces',len(out),'supported texels',sum(d['supportedTexels']for d in out.values()),'atlas size',size,flush=True)
