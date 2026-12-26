"""Metadata only for previously omitted frames in three known journey
sequences. Predeclared original whole-photo reserve roles unchanged.
Query exact sequence-owned IDs, no broader crawling.
"""
import json,os,urllib.parse,urllib.request,concurrent.futures,datetime,math
from pathlib import Path
p=Path('quality-pilot-387/journey-expansion-1493');d=p/'sequence-continuity-1501';out=p/'omitted-camera-metadata-1502';out.mkdir(exist_ok=True);Q=json.load(open(d/'sequence-audit-1501-private.json'));T=os.environ['MAPILLARY_READ_TOKEN'];F='id,sequence,geometry,computed_geometry,computed_compass_angle,computed_rotation,computed_altitude,captured_at,is_pano,width,height'
ids=[(q['sequence'],i,id)for q in Q for i,id in enumerate(q.get('omittedIDs',[]))]
def one(x):
 s,i,id=x
 try:
  u='https://graph.mapillary.com/'+id+'?'+urllib.parse.urlencode({'fields':F});h={'Authorization':'OAuth '+T,'User-Agent':'Bund-reconstruction-research/1.0'}
  with urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=35)as r:q=json.load(r)
  q['_sequence']=s;print(s[:5],i,id,flush=True);return q
 except Exception as e:return {'id':id,'_sequence':s,'error':type(e).__name__}
rows=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=4)as e:
 for q in e.map(one,ids):
  rows.append(q)
  if len(rows)%10==0 or len(rows)==len(ids):(out/'omitted-metadata-1502-private.json').write_text(json.dumps(rows,indent=2))
G=json.load(open(p/'journey-map-plan-1493-public.json'));o=G['originWGS84'];rep=[]
for s in sorted({x[0]for x in ids}):
 v=[q for q in rows if q['_sequence']==s and q.get('computed_geometry')];pts=[[(q['computed_geometry']['coordinates'][0]-o['lon'])*o['metersPerDegLon'],(o['lat']-q['computed_geometry']['coordinates'][1])*o['metersPerDegLat']]for q in v];rep.append({'sequence':s,'newMetadataCount':len(v),'panoCount':sum(q.get('is_pano',False)for q in v),'localBoundsXZ':[min([q[0]for q in pts],default=None),min([q[1]for q in pts],default=None),max([q[0]for q in pts],default=None),max([q[1]for q in pts],default=None)],'providerAltitudeAvailable':sum(q.get('computed_altitude')is not None for q in v)})
(out/'omitted-summary-1502-public.json').write_text(json.dumps({'sequences':rep,'limits':'Provider metadata only; no source bytes or pose registration. New frames require frozen reserves before acquisition.'},indent=2));print(rep,flush=True)
