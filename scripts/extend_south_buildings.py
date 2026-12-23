"""Append southern context footprints from a public OSM Overpass query."""
import json,math,sys
from pathlib import Path
p=Path('data/bund-osm.json');data=json.loads(p.read_text());lat,lon=data['origin'];known={q['id'] for q in data['west']};source=json.load(open(sys.argv[1]));added=[]
for e in source['elements']:
 id=str(e['id'])
 if id in known or 'geometry' not in e:continue
 coords=e['geometry'];ring=[[round((q['lon']-lon)*111320*math.cos(math.radians(lat)),2),round((lat-q['lat'])*111320,2)] for q in coords]
 if ring[0]==ring[-1]:ring.pop()
 if len(ring)<3 or max(z for x,z in ring)<385:continue
 tags=e.get('tags',{});h=15.;hs='estimated'
 try:
  if tags.get('height'):h=float(tags['height'].split()[0]);hs='osm_height'
  elif tags.get('building:levels'):h=float(tags['building:levels'])*3.7;hs='osm_levels'
 except ValueError:pass
 data['west'].append({'id':id,'name':tags.get('name:en',tags.get('name','')),'ring':ring,'height':round(h,2),'heightSource':hs});added.append(id)
p.write_text(json.dumps(data,separators=(',',':'))+'\n');print('Added OSM buildings',len(added),added)
