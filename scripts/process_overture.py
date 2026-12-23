"""Add non-overlapping Overture building footprints outside the mapped promenade.
Requires Shapely; source is Overture release 2026-12-16.0 building theme, ODbL.
Usage: python scripts/process_overture.py shanghai.geojson
"""
import sys,json,math,collections,bisect,gzip
from pathlib import Path
from shapely.geometry import Polygon,shape
from shapely.ops import transform,unary_union
m=json.loads(Path('data/bund-osm.json').read_text());plaza=json.loads(Path('data/promenade-osm.json').read_text())
lat0,lon0=m['origin'];mx=111320*math.cos(math.radians(lat0));mz=111125
existing=unary_union([Polygon(b['ring']).buffer(0) for b in m['west']+m['east']]).buffer(2)
rows=m['shoreline'];pz=plaza['rows']
def lerp(data,z,col):
 i=max(0,min(len(data)-2,bisect.bisect_right([r[0] for r in data],z)-1));a,b=data[i:i+2];t=(z-a[0])/(b[0]-a[0]);return a[col]+(b[col]-a[col])*t
def valid_bank(poly):
 pts=poly.exterior.coords
 if all(-700<z<700 and -1100<x<=lerp(rows,z,1)-2 and (not -450<=z<=450 or x<lerp(pz,z,5)-7) for x,z in pts):return 'west'
 if all(-700<z<700 and lerp(rows,z,2)+2<=x<2180 for x,z in pts):return 'east'
 return None
input_path=Path(sys.argv[1]);raw=gzip.open(input_path,'rt').read() if input_path.suffix=='.gz' else input_path.read_text()
features=json.loads(raw)['features'];new=[];stats=collections.Counter()
for f in features:
 p=f['properties'];g=shape(f['geometry']);g=transform(lambda lon,lat:((lon-lon0)*mx,(lat0-lat)*mz),g)
 if not g.is_valid:g=g.buffer(0)
 for k,poly in enumerate(g.geoms if g.geom_type=='MultiPolygon' else [g]):
  if poly.geom_type!='Polygon' or poly.area<30:stats['tiny']+=1;continue
  if poly.intersection(existing).area/poly.area>.10:stats['overlap']+=1;continue
  bank=valid_bank(poly)
  if not bank:stats['outside or near water/route']+=1;continue
  if len(poly.interiors):stats['courtyard omitted']+=1;continue
  ring=[[round(x,2),round(z,2)] for x,z in list(poly.simplify(.38,preserve_topology=True).exterior.coords)[:-1]]
  if len(ring)<3:continue
  if p.get('height') and p['height']>0:h=float(p['height']);hs='Overture height'
  elif p.get('num_floors') and p['num_floors']>0:h=float(p['num_floors'])*3.7;hs='Overture floor estimate'
  else:h=12;hs='estimated'
  source=[{q:v for q,v in item.items() if q in ['dataset','license','record_id'] and v is not None} for item in p['sources']]
  new.append({'id':'ovt-'+p['id']+(f'-{k}' if k else ''),'ring':ring,'height':round(h,2),'heightSource':hs,'bank':bank,'source':source})
  stats[bank]+=1
new.sort(key=lambda b:b['id']);print('input',len(features),'counts',dict(stats),'added',len(new),flush=True)
out={'source':'Overture Maps Foundation, 2026-12-16.0 buildings theme, ODbL 1.0','bounds':[121.481,31.232,121.505,31.248],'context':new}
Path('data/overture-context.json').write_text(json.dumps(out,ensure_ascii=False,separators=(',',':'))+'\n')
