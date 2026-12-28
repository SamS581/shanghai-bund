"""Denser source-native facade texels on actual mapped physical geometry.
Every view is prequalified by nearby verified first-hit training rays; exact
camera projection samples source pixel at the UV location, instead of nearest
ray color. Multi-view corroboration required. No reserve source data used."""
import numpy as np,json,warnings,math
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates,gaussian_filter,binary_erosion
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=np.load(R/'northern-proxy-facade-training-rays-private.npz');faces=Q['face'];P=Q['world'];Rows=Q['rows'];D=json.load(open(R/'northern-proxy-facade-face-audit-private.json'));A=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));off={int(i):np.array(v)for i,v in A['independentAnchorOffsets'].items()};B=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in B['corrections'].items()};train=sorted(set(Rows.tolist()));images={i:np.asarray(Image.open(R/f"{cs[i]['prefix']}-{cs[i]['part']}{i}-private.jpg").convert('RGB')).astype(np.float32)/255 for i in train};assert all(cs[i]['part']=='training' for i in train)
N=32;u,v=np.meshgrid((np.arange(N)+.5)/N,(np.arange(N)+.5)/N);grid=np.stack([u,v],-1).reshape(-1,2);accepted=[]
for key,d in D.items():
 if d['trainingViewCount']<4 or d['samples']<28 or not d['material'].startswith('1651 mapped facade proxy'):continue
 ix=faces==int(key);xyz=P[ix];row=Rows[ix];mn,mx=d['uBounds'];zn,zx=d['zBounds'];H=np.asarray(d['horizontal']);V=np.asarray(d['vertices']);uv=np.c_[(xyz@H-mn)/(mx-mn),(xyz[:,2]-zn)/(zx-zn)]
 poly=np.c_[(V@H-mn)/(mx-mn),(V[:,2]-zn)/(zx-zn)];inside=np.zeros(len(grid),bool)
 # Polygon inclusion in actual local UV, avoid rectangular fill on triangle.
 for i in range(len(poly)):
  a=poly[i-1];b=poly[i];e=((a[1]>grid[:,1])!=(b[1]>grid[:,1])) & (grid[:,0]< (b[0]-a[0])*(grid[:,1]-a[1])/((b[1]-a[1])+1e-12)+a[0]);inside^=e
 W=np.c_[poly,np.ones(len(poly))];T=np.linalg.lstsq(W,V,rcond=None)[0];world=np.c_[grid,np.ones(len(grid))]@T;src=world[:,[0,2,1]]*[1,1,-1];viewColors=[]
 for i in np.unique(row):
  m=row==i
  if m.sum()<4 or i not in corr:continue
  # Proximity radius is bounded in normalized face units; unrelated or
  # occluded face UV regions remain unsupported.
  dist,_=cKDTree(uv[m]).query(grid,k=1);support=(dist<.095)&inside
  if support.sum()<10:continue
  q=cs[i];assert q['part']=='training';v0=(src-C[i])@np.array(q['cameraFrame']).T;xy=np.asarray(q['principal'])+q['focalPx']*v0[:,:2]/v0[:,2,None];xy+=off[i];dd=corr[i];w=(dd['xMagnolia']-xy[:,0])/(dd['xMagnolia']-dd['xClock']);xy[:,0]+=w*dd['relativeDx'];xy[:,1]+=w*dd['relativeDy'];im=images[i];h,ww=im.shape[:2];valid=support&(v0[:,2]>2)&(xy[:,0]>=0)&(xy[:,0]<ww-1)&(xy[:,1]>=0)&(xy[:,1]<h-1);p=np.stack([map_coordinates(im[:,:,k],[xy[:,1],xy[:,0]],order=1,mode='nearest')for k in range(3)],-1);lum=p.mean(-1);chrom=p.max(-1)-p.min(-1);valid&=(lum>.13)&(lum<.83)&(chrom<.32)&~((p[:,0]>.64)&(p[:,0]-p[:,2]>.13));viewColors.append(np.where(valid[:,None],p,np.nan))
 if len(viewColors)<3:continue
 A=np.stack(viewColors)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(A,axis=0);de=np.sqrt(np.nanmean((A-med)**2,-1));good=(np.sum(np.isfinite(de)&(de<.055),axis=0)>=3)&inside
 good=binary_erosion(good.reshape(N,N),iterations=1);n=int(good.sum())
 if n<45:continue
 med=med.reshape(N,N,3);col=np.nanmedian(med[good],axis=0);spread=float(np.median(np.std(med[good],axis=0)))
 if col.mean()>.72 and spread<.045:continue
 tex=np.broadcast_to(col,(N,N,3)).copy();tex[good]=med[good];mask=(np.clip(gaussian_filter(good.astype(float),.8),0,1)*good).astype(float);accepted.append((key,d,tex,mask,n,spread))
assert accepted
K=math.ceil(math.sqrt(len(accepted)));pad=N+2;size=K*pad;atlas=np.zeros((size,size,3),float);mask=np.zeros((size,size),float);out={}
for j,(key,d,tex,m,n,s) in enumerate(accepted):
 x=j%K*pad;y=j//K*pad;atlas[y:y+pad,x:x+pad]=np.pad(tex[::-1],((1,1),(1,1),(0,0)),mode='edge');mask[y+1:y+N+1,x+1:x+N+1]=m[::-1];out[key]=dict(**d,atlasRect=[(x+1)/size,1-(y+N+1)/size,N/size,N/size],supportedTexels=n,trainingColorSpread=s)
Image.fromarray(np.uint8(np.clip(atlas*255,0,255))).save(R/'northern-proxy-native-uv-atlas-private.png');Image.fromarray(np.uint8(mask*255)).save(R/'northern-proxy-native-uv-mask-private.png');(R/'northern-proxy-native-uv-atlas-private.json').write_text(json.dumps(dict(faces=out,tileSize=N,atlasSize=size,supportedTexels=sum(d['supportedTexels']for d in out.values()),limits='Source-native UV appearance sampled by exact independently calibrated projection; training first-hit support bounded to .095 normalized UV and 3 views agreement. No reserve data or claims about unobserved facades.'),indent=2));print('qualified source-native proxy faces',len(out),'supported texels',sum(d['supportedTexels']for d in out.values()),'atlas size',size,flush=True)
