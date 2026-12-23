"""Range-download the single STAC-intersecting Overture 2026-12-16.0 Parquet shard. Requires PyArrow and Shapely; writes the requested bbox as GeoJSON. See data/README.md."""
import urllib.request,io,sys,math,json
from pathlib import Path
import pyarrow.parquet as pq
from shapely import wkb
from shapely.geometry import mapping
file='part-00483-adf1c775-86f0-5ccb-8516-ea26b56b2a33-c000.zstd.parquet'
url='https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/release/2026-12-16.0/theme=buildings/type=building/'+file
class RangeFile(io.RawIOBase):
 def __init__(self,url,size):
  self.url=url;self.size=size;self.pos=0;self.total=0;self.cache={}
 def readable(self): return True
 def seekable(self): return True
 def tell(self): return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
  return self.pos
 def read(self,n=-1):
  if n<0:n=self.size-self.pos
  n=min(n,self.size-self.pos)
  if n<=0:return b''
  a,b=self.pos,self.pos+n-1
  key=(a,b)
  if key not in self.cache:
   req=urllib.request.Request(self.url,headers={'Range':f'bytes={a}-{b}','User-Agent':'BundDigitalTwinResearch/1.0'})
   with urllib.request.urlopen(req,timeout=60) as resp:
    if resp.status!=206:raise RuntimeError(f'Unexpected HTTP {resp.status}, expecting range')
    data=resp.read()
   if len(data)!=n:raise RuntimeError(f'short response {len(data)} != {n}')
   self.total+=len(data);self.cache[key]=data
   print('range',a,b,'transferred',round(self.total/1e6,2),'MB',flush=True)
  self.pos+=n;return self.cache[key]
 def readinto(self,b):
  data=self.read(len(b));b[:len(data)]=data;return len(data)
f=RangeFile(url,494532624);p=pq.ParquetFile(f)
print(p.schema.names,p.metadata.num_row_groups,flush=True)
bbox=(121.481,31.232,121.505,31.248)
indices={}
for i in range(p.metadata.row_group(0).num_columns):
 c=p.metadata.row_group(0).column(i)
 if c.path_in_schema.startswith('bbox.'):indices[c.path_in_schema.split('.')[-1]]=i
print(indices,flush=True)
groups=[]
for i in range(p.metadata.num_row_groups):
 g=p.metadata.row_group(i);s={k:g.column(j).statistics for k,j in indices.items()}
 if s['xmin'].min<=bbox[2] and s['xmax'].max>=bbox[0] and s['ymin'].min<=bbox[3] and s['ymax'].max>=bbox[1]:groups.append(i)
print('intersecting row groups',groups,flush=True)
features=[]
cols=['id','sources','geometry','bbox','height','num_floors','names','class']
for group in groups:
 table=p.read_row_group(group,columns=cols,use_threads=False)
 for row in table.to_pylist():
  b=row['bbox']
  if b['xmin']>bbox[2] or b['xmax']<bbox[0] or b['ymin']>bbox[3] or b['ymax']<bbox[1]:continue
  geom=wkb.loads(row.pop('geometry')); features.append({'type':'Feature','geometry':mapping(geom),'properties':row})
 print('features so far',len(features),flush=True)
Path(sys.argv[1] if len(sys.argv)>1 else 'shanghai.geojson').write_text(json.dumps({'type':'FeatureCollection','features':features},ensure_ascii=False))
print('Done',len(features),flush=True)
