"""Map current Overture footprints to licensed CNBH-10m 2020 height
estimate. Reported height, levels, raster, and fallback distinguished.
No fabricated high-rise accuracy or guaranteed roof elevation.
"""
import json,hashlib,numpy as np,warnings
from pathlib import Path
import rasterio
from rasterio.warp import transform,transform_bounds
from rasterio.windows import from_bounds
import pyarrow as pa,pyarrow.parquet as pq
import shapely
p=Path('quality-pilot-387/journey-expansion-1493/elevated-city-1506');path=p/'CNBH10m_X121Y31.tif'
assert hashlib.md5(path.read_bytes()).hexdigest()=='72fccc03160010daeb697220e2c0db1b'
bb=(121.42,31.18,121.57,31.30)
with rasterio.open(path)as src:
 b=transform_bounds('EPSG:4326',src.crs,*bb,densify_pts=21);w=from_bounds(*b,transform=src.transform).round_offsets().round_lengths();a=src.read(1,window=w);T=src.window_transform(w);crs=src.crs;profile=src.profile.copy();profile.update(width=a.shape[1],height=a.shape[0],transform=T,compress='deflate')
 with rasterio.open(p/'CNBH-shanghai-window-1509.tif','w',**profile)as dst:dst.write(a,1)
 print('raster window',a.shape,'valid positive',float(np.mean(np.isfinite(a)&(a>0))),'quantiles',np.quantile(a[np.isfinite(a)&(a>0)],[0,.1,.5,.9,.99,1]).tolist(),flush=True)
D=pq.read_table(p/'building-20261216.parquet');G=shapely.from_wkb(np.array(D['geometry'].to_pylist(),dtype=object),on_invalid='ignore');valid=~shapely.is_missing(G)&~shapely.is_empty(G);pts=shapely.point_on_surface(G);lon=shapely.get_x(pts);lat=shapely.get_y(pts);xx=np.zeros(len(G));yy=np.zeros(len(G));ix=np.flatnonzero(valid);X,Y=transform('EPSG:4326',crs,lon[ix].tolist(),lat[ix].tolist());xx[ix]=X;yy[ix]=Y
c,r=(~T)*(xx,yy);r=np.floor(r).astype(int);c=np.floor(c).astype(int);inside=valid&(r>=1)&(r<a.shape[0]-1)&(c>=1)&(c<a.shape[1]-1);ras=np.full(len(G),np.nan,'f4');center=np.full(len(G),np.nan,'f4');ind=np.flatnonzero(inside);center[ind]=a[r[ind],c[ind]]
neigh=np.stack([a[r[ind]+i,c[ind]+j]for i in(-1,0,1)for j in(-1,0,1)],1).astype('f4');neigh[(neigh<=0)|~np.isfinite(neigh)]=np.nan
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(neigh,axis=1)
ras[ind]=np.where((center[ind]>1)&np.isfinite(center[ind]),center[ind],med)
height=np.array(D['height'].to_pylist(),'f4');level=np.array(D['num_floors'].to_pylist(),'f4');under=np.array([q is True for q in D['is_underground'].to_pylist()]);area=shapely.area(G)*95183.2*111324.7
result=np.zeros(len(G),'f4');method=np.full(len(G),'unknown','U24');m=valid&~under&(np.isfinite(area))&(area>2)
h=m&np.isfinite(height)&(height>=2)&(height<=700);result[h]=height[h];method[h]='overture_height'
l=m&~h&np.isfinite(level)&(level>=1)&(level<=160);result[l]=np.clip(level[l]*3.25,3,520);method[l]='overture_levels_est'
k=m&~h&~l&np.isfinite(ras)&(ras>=1.8)&(ras<=250);result[k]=np.clip(ras[k],2.5,200);method[k]='cnbh_2020_est'
fallback=m&~h&~l&~k;result[fallback]=np.clip(4.0+1.75*np.log1p(area[fallback]/60),4,18.);method[fallback]='area_fallback'
method[~m]='excluded';valididx=np.flatnonzero(m);report={str(tag):int(np.sum(method==tag))for tag in np.unique(method)}
out=D.select([q for q in ('id','names','sources','class','subtype','facade_color','roof_color','roof_shape','height','num_floors','has_parts','geometry','bbox')if q in D.column_names]).append_column('candidate_height_m',pa.array(result)).append_column('height_method',pa.array(method.tolist())).append_column('footprint_area_m2_approx',pa.array(area.astype('f4'))).append_column('representative_lon',pa.array(lon)).append_column('representative_lat',pa.array(lat));out=out.take(pa.array(valididx))
f=p/'city-building-height-1509.parquet';pq.write_table(out,f,compression='zstd');crop=p/'CNBH-shanghai-window-1509.tif'
rep={'buildingFootprintsInput':len(D),'includedValidAboveGroundFootprints':len(out),'heightMethodCounts':report,'mappedHeightOrLevelsCount':int(h.sum()+l.sum()),'rasterEstimateCount':int(k.sum()),'fallbackCount':int(fallback.sum()),'candidateHeightQuantilesM':np.quantile(result[m],[0,.1,.5,.9,.99,1]).tolist(),'rasterCropSize':list(a.shape),'rasterCropSHA256':hashlib.sha256(crop.read_bytes()).hexdigest(),'heightTableSHA256':hashlib.sha256(f.read_bytes()).hexdigest(),'heightTableBytes':f.stat().st_size,'rasterSource':'Wu CNBH-10m 2020 CC BY4.0 https://doi.org/10.5281/zenodo.7064268','footprintSource':'Overture Maps 2026-12-16.0 ODbL 1.0','limits':'Reported map heights and model-derived 2020 raster heights are NOT surveys; levels and missing values estimated. Landmark geometry and current changes override generic context. No actual render yet.'}
(p/'height-1509-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
