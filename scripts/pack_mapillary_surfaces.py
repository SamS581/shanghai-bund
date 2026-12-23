"""Pack cross-supported spherical depth and cropped static architecture
into compact WebP textures. Do not fill holes or bridge discontinuities.
Source and derivative textures: andreymaznyak / Mapillary, CC BY-SA 4.0."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
p=argparse.ArgumentParser();p.add_argument('dense',type=Path);p.add_argument('output',type=Path);p.add_argument('report',type=Path);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
meta=json.load(open(a.dense/'metrics.json'));poses=json.load(open('data/reconstruction/mapillary-2026-refined.json'))['poses']
m=json.load(open('data/bund-osm.json'));samples=[]
for b in m['west']:
 p=np.array(b['ring'])
 for x,y in zip(p,np.roll(p,1,axis=0)):
  samples.extend(np.linspace(x,y,max(2,int(np.linalg.norm(x-y)/.5))))
maptree=cKDTree(samples)
def valid_triangle(depth,valid,ix):
 d=[depth[j,k] for j,k in ix]
 return all(valid[j,k] for j,k in ix) and max(d)-min(d)<max(3,.07*min(d))
for i,row in enumerate(meta['views']):
 q=np.load(a.dense/f'dense-{i}.npz');depth=q['depth'];valid=q['valid']&(q['world'][...,1]>.2);H,W=depth.shape
 # RG stores linear depth in centimetres (up to 655 m); B is a support mask.
 d=np.rint(depth*100).astype(np.uint16);packed=np.stack((d>>8,d&255,valid*255),-1).astype(np.uint8)
 Image.fromarray(packed).save(a.output/f'view-{i}-depth.webp',lossless=True,method=6)
 # Mask source imagery outside the selected region. No identifiable crowd
 # pixels are intentionally included. Source texture uses original resolution.
 image=q['rgb'][...,::-1].copy();mask=np.repeat(np.repeat(q['mask'],2,0),2,1)
 image[~mask]=0;Image.fromarray(image).save(a.output/f'view-{i}-color.webp',quality=93,method=6)
 triangles=0
 for j in range(H-1):
  for k in range(W-1):
   for ix in [[(j,k),(j+1,k),(j,k+1)],[(j,k+1),(j+1,k),(j+1,k+1)]]:
    triangles+=valid_triangle(depth,valid,ix)
 row.update(exportedSupport=int(valid.sum()),triangles=int(triangles),mapEdgeMedianM=float(np.median(maptree.query(q['world'][valid][:,[0,2]])[0])),pose=poses[i],grid=[W,H],crop=[1024,320,2048,540])
meta['textureLicense']='CC BY-SA 4.0, andreymaznyak / Mapillary; derived cropped images and geometry; source links in the capture manifest.'
meta['triangleRule']='Three cross-supported samples, all above nominal base; maximum edge depth variation 3 m or 7%. No gap filling.'
a.report.write_text(json.dumps(meta,indent=2)+'\n')
print([(v['triangles'],v['mapEdgeMedianM']) for v in meta['views']])
