"""Open 2026 Sentinel visual RGB for distant context, not street-level
texture. Mask all mapped building footprints and water before deriving
a coherent ground-only color atlas, to avoid painting duplicate roofs
under extruded geometry. Unsupported pixels fill nearest observed land
color (explicit inference), no whole-scene photo projection.
"""
from pathlib import Path
import json,numpy as np,hashlib
import pyarrow.parquet as pq,shapely,rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy.ndimage import distance_transform_edt, gaussian_filter
from PIL import Image
p=Path('quality-pilot-387/journey-expansion-1493/elevated-city-1506');D=json.load(open(p/'sentinel-1507-public.json'));I=np.asarray(Image.open(p/'sentinel-city-tci-1507.png').convert('RGB'),'f4')/255;scl=np.asarray(Image.open(p/'sentinel-city-scl-1507.png'));H,W=I.shape[:2];T=from_bounds(*D['boundsWGS84'],W,H)
def mask(file):
 g=shapely.from_wkb(np.array(pq.read_table(p/file,columns=['geometry'])['geometry'].to_pylist(),dtype=object),on_invalid='ignore');g=shapely.make_valid(g);good=[(x,1)for x in g if x is not None and not x.is_empty and x.geom_type in ('Polygon','MultiPolygon')];return rasterize(good,out_shape=(H,W),transform=T,fill=0,dtype='u1',all_touched=False)>0
B=mask('building-20261216.parquet');water=mask('water-20261216.parquet');bad=np.isin(scl,[0,1,3,8,9,10,11]);valid=~(B|water|bad)&(I.max(2)>.025)
# Nearest valid land fill; modest lowpass on filled pixels only. This
# deliberately removes observed roof/river imagery from land texture.
distance,inds=distance_transform_edt(~valid,return_indices=True);fill=I[inds[0],inds[1]];sm=np.stack([gaussian_filter(fill[:,:,k],1.0)for k in range(3)],2);out=np.where(valid[:,:,None],I,sm);out[water]=np.array([.42,.46,.45]);f=p/'sentinel-land-ground-1511.png';Image.fromarray(np.uint8(np.clip(out,0,1)*255+.5)).save(f);Image.fromarray(np.uint8(valid*255)).save(p/'sentinel-land-support-1511.png')
rep={'actualLandSourcePixelFraction':float(valid.mean()),'buildingRoofMaskedFraction':float(B.mean()),'waterMaskedFraction':float(water.mean()),'badClassFraction':float(bad.mean()),'maxLandFillDistancePx':float(np.max(distance[~water])),'imageSize':[W,H],'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'attribution':D['attribution'],'limits':'10m Sentinel visual ground-color context; masked buildings/water; unsupported pixels inferred nearest-land fill, not calibrated absolute reflectance. Do not use as close-range paving or real-time illumination.'};(p/'ground-1511-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
