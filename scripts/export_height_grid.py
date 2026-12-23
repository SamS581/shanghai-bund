"""Extract an independent 8-bit metre-quantized height grid from WGS84 GeoTIFF.
Requires osgeo and numpy. See data/HEIGHTS.md for source and GDAL crop steps.
"""
import sys,json,base64
from pathlib import Path
from osgeo import gdal
import numpy as np
gdal.UseExceptions()
ds=gdal.Open(sys.argv[1]); arr=ds.ReadAsArray(); gt=ds.GetGeoTransform()
valid=np.isfinite(arr)&(arr>0)&(arr<254)
q=np.full(arr.shape,255,dtype=np.uint8);q[valid]=np.maximum(1,np.rint(arr[valid])).astype('uint8')
data=dict(source='CNBH-10m (2020), Wanben Wu, CC BY 4.0',doi='10.5281/zenodo.7923866',width=arr.shape[1],height=arr.shape[0],geotransform=gt,encoding='base64 uint8 metres; 255=nodata',pixels=base64.b64encode(q.tobytes()).decode())
Path('data/cnbh-grid.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
