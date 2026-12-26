"""Inspect Mapillary public read-only capture metadata around North Bund
AIA/Raffles towers for actual daylight facade candidates. Restrict scope to
project geography; no access token persistence. No source color/geometry use
until image and capture date inspection verifies visible architecture."""
import urllib.request,urllib.parse,os,json,datetime,math
from pathlib import Path
p=Path('quality-pilot-387/north-context-mapillary-1214');token=os.environ['MAPILLARY_READ_TOKEN'];regions=[
 ('southWest','121.4950,31.2480,121.5015,31.2536'),('southEast','121.5015,31.2480,121.5065,31.2536'),
 ('westernApproach','121.4950,31.2536,121.4998,31.2578'),('northernApproach','121.4998,31.2556,121.5065,31.2595'),
 ('nearParcels','121.4998,31.2536,121.5065,31.2556')]
F='id,sequence,geometry,computed_geometry,computed_compass_angle,captured_at,is_pano,width,height';rows=[]
for name,bbox in regions:
 params={'fields':F,'bbox':bbox,'limit':500,'start_captured_at':'2023-01-01T00:00:00Z'}
 url='https://graph.mapillary.com/images?'+urllib.parse.urlencode(params)
 try:
  req=urllib.request.Request(url,headers={'Authorization':'OAuth '+token,'User-Agent':'Bund-reconstruction-research/1.0'})
  q=json.load(urllib.request.urlopen(req,timeout=45));data=q.get('data',[]);rows.append({'region':name,'count':len(data),'data':data,'more':bool(q.get('paging',{}).get('next'))});print(name,len(data),sum(bool(x.get('is_pano')) for x in data),flush=True)
 except Exception as e:print(name,type(e).__name__,flush=True)
(p/'aia-raffles-query-1281-private.json').write_text(json.dumps(rows,indent=2))
