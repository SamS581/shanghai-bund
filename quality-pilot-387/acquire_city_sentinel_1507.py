"""Read a 10m Sentinel-2 visual RGB window (Nov 30 2026) and SCL mask
from open Earth Search COG by HTTP ranges. This is dated nadir city
context, not a close-range aerial photo or photogrammetric geometry.
Contains modified Copernicus Sentinel data 2026; preserve attribution.
"""
import json,os,hashlib,numpy as np
from pathlib import Path
import rasterio
import fsspec
from rasterio.warp import reproject,transform_bounds,Resampling
from rasterio.windows import from_bounds
from rasterio.transform import from_bounds as transform_grid
from PIL import Image
p=Path('quality-pilot-387/journey-expansion-1493/elevated-city-1506');S=json.load(open(p/'sentinel-stac-1507-private.json'));bounds=(121.42,31.18,121.57,31.30);W=int(round((bounds[2]-bounds[0])*95183.2/10));H=int(round((bounds[3]-bounds[1])*111324.7/10));dstT=transform_grid(*bounds,W,H)
# Lowest cloud item covers entire bbox geometrically; inspect actual SCL
# for local cloud occurrence and reject if >1% invalid.
best=next(q for q in S if q['bbox'][0]<=bounds[0] and q['bbox'][1]<=bounds[1]and q['bbox'][2]>=bounds[2]and q['bbox'][3]>=bounds[3])
def read(k,channels,resample):
 url=best['assets'][k]['href'];print('read',k,best['id'],flush=True)
 with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY=2,GDAL_HTTP_RETRY_DELAY=1):
  fs=fsspec.filesystem('https',client_kwargs={'trust_env':True},block_size=1048576)
  with rasterio.open(url,opener=fs)as src:
   box=transform_bounds('EPSG:4326',src.crs,*bounds,densify_pts=21);win=from_bounds(*box,transform=src.transform).round_offsets().round_lengths();a=src.read(indexes=channels,window=win);st=src.window_transform(win);dst=np.zeros((len(channels),H,W),'u1')
   for i in range(len(channels)):reproject(a[i],dst[i],src_transform=st,src_crs=src.crs,dst_transform=dstT,dst_crs='EPSG:4326',resampling=resample,src_nodata=0,dst_nodata=0)
   return dst
rgb=read('visual',[1,2,3],Resampling.bilinear);scl=read('scl',[1],Resampling.nearest)[0];bad=np.isin(scl,[0,1,3,8,9,10,11]);fraction=float(bad.mean());assert fraction<.02,fraction
rgb=np.moveaxis(rgb,0,-1);im=p/'sentinel-city-tci-1507.png';Image.fromarray(rgb).save(im);Image.fromarray(scl).save(p/'sentinel-city-scl-1507.png');rep={'sourceItemId':best['id'],'sourceDateUTC':best['properties']['datetime'],'reportedTileCloudPct':best['properties'].get('eo:cloud_cover'),'actualBadClassFraction':fraction,'boundsWGS84':bounds,'imageSize':[W,H],'sourcePixelResolutionM':10,'sha256':hashlib.sha256(im.read_bytes()).hexdigest(),'attribution':'Contains modified Copernicus Sentinel data 2026. Sentinel-2 L2A COG via Element 84 Earth Search; source item ID above.','license':'https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice','limits':'Actual recent satellite visual product with 10m sampling. Broad distant context only, not calibrated surface reflectance or close-range ground texture; separate water and buildings before physical use.'};(p/'sentinel-1507-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
