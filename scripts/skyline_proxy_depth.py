"""Geo-constrained photographic skyline proxy with real source pixels.
This estimates per-ray depths from OSM footprint intersections and height data,
with manually identified landmark depth priors. It is not photogrammetry.
Usage: python scripts/skyline_proxy_depth.py PHOTO.jpg BUILDINGS.json
"""
from PIL import Image,ImageDraw,ImageFilter
import numpy as np,json,sys,hashlib
from pathlib import Path
from scipy.ndimage import distance_transform_edt,median_filter
photo=Image.open(sys.argv[1]).convert('RGB')
alpha=Image.open('public/photos/pudong.webp').getchannel('A')
W,H=960,427
mask=np.asarray(alpha.resize((W,H),Image.Resampling.LANCZOS))>40
# Known geographic positions and image landmarks establish the azimuth law.
# Horizontal equirectangular angles are not assumed; the source is a rectilinear
# photographic approximation with unknown exact lens correction/cropping.
from scipy.optimize import least_squares
anchor=np.array([.1,-198.8])
px=np.array([302.,541.,608.]);xz=np.array([[817.2718,-218.8545],[1607.05286,347.28857],[1446.49533,462.26767]])
bear=np.arctan2(xz[:,1]-anchor[1],xz[:,0]-anchor[0])
fit=least_squares(lambda p:np.arctan((px-480)/p[0])+p[1]-bear,[660,.23],bounds=([350,-.5],[1200,.8]))
f,heading=fit.x;angles=np.arctan((np.arange(W)+.5-480)/f)+heading
# Bottom shoreline in the masked reference is y≈374. Ground is represented at
# a consistent height; this is an explicit visual calibration rather than the
# previous tower-tip-only camera fit.
baseY=374.;fy=620.
worldHeightFactor=np.clip((baseY-(np.arange(H)+.5))/fy,0,None)
buildings=json.load(open(sys.argv[2]))
depth=np.full((H,W),np.nan,dtype='float32')
for i,t in enumerate(angles):
 d=np.array([np.cos(t),np.sin(t)])
 hits=[]
 for b in buildings:
  ring=np.asarray(b['ring'])-anchor
  q=np.roll(ring,-1,axis=0);edge=q-ring
  denom=d[0]*edge[:,1]-d[1]*edge[:,0];valid=abs(denom)>1e-9
  dist=np.divide(ring[:,0]*edge[:,1]-ring[:,1]*edge[:,0],denom,out=np.full(len(ring),np.nan),where=valid)
  frac=np.divide(ring[:,0]*d[1]-ring[:,1]*d[0],denom,out=np.full(len(ring),np.nan),where=valid)
  use=(dist>300)&(frac>=0)&(frac<=1)
  if use.any():hits.append((float(np.min(dist[use])),b['height']))
 for dist,h in sorted(hits,reverse=True):
  depth[worldHeightFactor*dist<=h,i]=dist
# Propagate proxy distances where the captured silhouette extends beyond the
# imperfect map geometry; the photographic alpha, not the proxy, controls shape.
valid=mask&np.isfinite(depth)
idx=distance_transform_edt(~valid,return_distances=False,return_indices=True)
depth=depth[tuple(idx)]
depth=median_filter(depth,size=5)
# Explicit landmark image polygons keep towers coherent despite inaccurate
# box footprints and occlusions. The priors are approximate plan distances.
def assign(poly,dist):
 m=Image.new('L',(W,H));ImageDraw.Draw(m).polygon(poly,fill=255)
 depth[np.asarray(m)>0]=dist
# Pearl mast and spheres above neighboring building silhouettes.
assign([(301,30),(305,30),(306,113),(309,120),(310,152),(316,158),(316,179),(308,184),(307,284),(311,290),(316,299),(316,322),(290,333),(271,319),(270,300),(280,291),(285,181),(280,176),(279,158),(288,152),(293,120),(297,113)],float(np.linalg.norm(xz[0]-anchor)))
# Three skyline shafts; keep lower occluding buildings in their nearer layer.
assign([(525,193),(555,193),(558,303),(540,306),(526,302)],float(np.linalg.norm(xz[1]-anchor)))
assign([(596,118),(618,118),(624,259),(590,262)],float(np.linalg.norm(xz[2]-anchor)))
# The image's bottom strip includes trees, museum and shore; cap to nearest
# inferred actual frontage where map extrusion is missing.
depth=np.clip(depth,300,2400)
encoded=np.rint(depth/2400*65535).astype('uint16')
packed=np.stack((encoded>>8,encoded&255,np.where(mask,255,0)),axis=-1).astype('uint8')
out=Path('public/panorama')
Image.fromarray(packed).save(out/'pudong-proxy-depth.webp',lossless=True,method=6)
# Preserve the original high-resolution daytime source under the existing
# documented silhouette, not the low-resolution color of the projection asset.
rgb=photo.resize((3840,1709),Image.Resampling.LANCZOS);rgb.putalpha(alpha.resize(rgb.size,Image.Resampling.LANCZOS));rgb.save(out/'pudong-proxy-photo.webp',quality=90,method=6)
meta=dict(source='DvTor8303, Pudong Skyline from The Bund 20260417, CC0',source_sha256=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),anchor=anchor.tolist(),f=float(f),heading=float(heading),fy=fy,baseY=baseY,width=W,height=H,depthMax=2400,azimuth_fit_residual_degrees=np.degrees(np.arctan((px-480)/f)+heading-bear).tolist(),proxy_depth_support_fraction=float(valid.sum()/mask.sum()),limitations='Map-derived depth with manual priors. No measured surface depth. Source photograph contributes visible silhouette only. Approximate ground-aligned vertical scale. Disocclusions and unphotographed sides remain unsolved.')
Path('data/reconstruction/pudong-proxy.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps(meta,indent=2))

# Rigid photographic layers are a more useful wide-baseline representation
# than a per-ray mesh connecting unrelated building depths. Polygons below
# mark visible portions at source resolution; occluded surfaces are unknown.
labels=np.zeros((H,W),dtype='uint8');descriptors=[]
def layer(name,poly,dist=None):
 ident=len(descriptors)+1;m=Image.new('L',(W,H));ImageDraw.Draw(m).polygon(poly,fill=255)
 sel=(np.asarray(m)>0)&mask
 if not sel.any():return
 labels[sel]=ident
 if dist is None:dist=float(np.median(depth[sel]))
 descriptors.append(dict(id=ident,name=name,distance=float(dist)))
# Farther silhouettes first, foreground features override only where visible.
layer('far west skyline',[(76,250),(155,250),(155,374),(76,374)])
layer('left historic block',[(155,250),(197,250),(197,374),(155,374)])
layer('left glass complex',[(197,260),(269,260),(269,374),(197,374)])
layer('mid-left tower group',[(312,255),(364,255),(364,374),(312,374)])
layer('slender glass tower',[(365,248),(410,248),(410,374),(365,374)])
layer('left low skyline',[(410,300),(461,300),(461,374),(410,374)])
layer('glass tower left of triple cluster',[(461,228),(504,228),(504,374),(461,374)])
layer('Jin Mao and adjacent glass',[(503,215),(544,215),(544,373),(503,373)],1550)
layer('World Financial Center',[(526,193),(557,193),(560,342),(542,342),(520,335)],float(np.linalg.norm(xz[1]-anchor)))
layer('mid foreground glass',[(549,268),(592,268),(592,374),(549,374)])
layer('Shanghai Tower',[(596,118),(619,118),(627,273),(584,273)],float(np.linalg.norm(xz[2]-anchor)))
layer('right blue glass',[(623,254),(665,254),(665,374),(623,374)])
layer('right brown glass',[(660,283),(704,283),(704,374),(660,374)])
layer('right gold tower',[(699,255),(739,255),(739,374),(699,374)])
layer('right slim glass',[(739,272),(776,272),(776,374),(739,374)])
layer('distant eastern skyline',[(776,307),(959,307),(959,374),(776,374)],1600)
layer('Oriental Pearl',[(301,30),(305,30),(306,113),(309,120),(310,152),(316,158),(316,179),(308,184),(307,284),(311,290),(316,299),(316,322),(290,333),(271,319),(270,300),(280,291),(285,181),(280,176),(279,158),(288,152),(293,120),(297,113)],float(np.linalg.norm(xz[0]-anchor)))
layer('Convention Center',[(238,334),(260,319),(285,315),(304,324),(335,317),(353,321),(377,322),(400,338),(402,365),(237,365)],550)
layer('Museum of Art and surrounding waterfront',[(421,352),(452,331),(467,340),(471,300),(535,300),(535,342),(554,346),(554,374),(421,374)],550)
layer('right waterfront mall',[(557,344),(584,321),(624,318),(650,338),(670,357),(670,374),(557,374)],730)
layer('shore trees and quay',[(78,365),(959,365),(959,379),(78,379)],570)
# Assign any small unmarked captured pixels by nearest marked image region.
validLabel=labels>0
idx=distance_transform_edt(~validLabel,return_distances=False,return_indices=True)
labels=np.where(mask,labels[tuple(idx)],0).astype('uint8')
for row in descriptors:
 iy,ix=np.where(labels==row['id']);row['bounds']=[int(ix.min()),int(iy.min()),int(ix.max()+1),int(iy.max()+1)]
 row['pixels']=int(len(ix));row['centerX']=float((ix.min()+ix.max()+1)/2)
# RGB image, lossless WebP to avoid changing integer IDs.
Image.fromarray(np.stack((labels,np.zeros_like(labels),np.zeros_like(labels)),axis=-1)).save(out/'pudong-proxy-labels.webp',lossless=True,method=6)
meta['layers']=descriptors;meta['layer_limitations']='Hand-separated image regions assigned approximate planar radial distance; hidden facades and occlusion gaps remain unknown.'
Path('data/reconstruction/pudong-proxy.json').write_text(json.dumps(meta,indent=2)+'\n')
print('layers',len(descriptors))
