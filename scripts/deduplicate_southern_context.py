"""Keep OSM landmark footprints authoritative where they overlap previously
imported Overture context building outlines."""
import json
from pathlib import Path
from shapely.geometry import Polygon
p=Path('data/overture-context.json');context=json.loads(p.read_text());m=json.load(open('data/bund-osm.json'));west=[q for q in m['west'] if max(z for x,z in q['ring'])>375]
polys=[(q['id'],Polygon(q['ring']).buffer(0)) for q in west];ids={q[0] for q in polys};kept=[];dropped=[]
for b in context['context']:
 if b['bank']!='west':kept.append(b);continue
 same=any(str(v.get('record_id','')).split('@')[0].lstrip('w') in ids for v in b.get('source',[]))
 g=Polygon(b['ring']).buffer(0);overlap=False
 for id,q in polys:
  if g.is_empty or q.is_empty:continue
  if g.intersects(q) and g.intersection(q).area/max(min(g.area,q.area),1e-8)>.72:overlap=True;break
 if same or overlap:dropped.append(b['id'])
 else:kept.append(b)
context['context']=kept;p.write_text(json.dumps(context,separators=(',',':'))+'\n');print('Removed duplicate Overture context',len(dropped),dropped[:12])
