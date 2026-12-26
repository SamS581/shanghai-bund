"""Read-only Mapillary metadata audit for additional daytime pedestrian-height
source images on the actual west Bund waterfront. The prior six public day
training originals are kept distinct and existing reserves never promoted.
No token persistence or private source upload."""
from pathlib import Path
import urllib.request,urllib.parse,json,os,datetime,math,collections
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342');p.mkdir(exist_ok=True)
T=os.environ['MAPILLARY_READ_TOKEN']
def get(path,params):
 u='https://graph.mapillary.com/'+path+'?'+urllib.parse.urlencode(params);h={'Authorization':'OAuth '+T,'User-Agent':'Bund-reconstruction-research/1.0'}
 with urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=45) as r:return json.load(r)
# Exact provider metadata from representative already acquired day source and
# three known dusk camera positions anchors geographic scope.
anchor=[]
for id in ['1230114052021873','1172774121316435','727481023045182','2711812675937169']:
 q=get(id,{'fields':'id,sequence,geometry,computed_geometry,computed_altitude,computed_compass_angle,captured_at,creator'});anchor.append(q);print('anchor',id,q.get('computed_geometry'),q.get('sequence'),flush=True)
# WGS84 scope from actual west shore original pose anchors; query a grid of
# narrow north-south cells, preventing neighboring East Bank dominance.
f='id,sequence,geometry,computed_geometry,computed_compass_angle,captured_at,is_pano,width,height'
ac=anchor[0]['computed_geometry']['coordinates'];lon,lat=ac;rows=[]
for j in range(-4,5):
 for i in range(-1,2):
  x=lon+i*.0011;y=lat+j*.0011;bbox=f'{x-.00055},{y-.00055},{x+.00055},{y+.00055}'
  try:
   r=get('images',{'fields':f,'bbox':bbox,'limit':500,'start_captured_at':'2023-01-01T00:00:00Z'});v=r.get('data',[]);rows.append({'bbox':bbox,'data':v,'more':bool(r.get('paging',{}).get('next'))});print('cell',i,j,len(v),flush=True)
  except Exception as e:print('cell',i,j,type(e).__name__,flush=True)
(p/'metadata-1342-private.json').write_text(json.dumps({'anchors':anchor,'cells':rows},indent=2))
D={x['id']:x for r in rows for x in r['data']};groups=collections.defaultdict(list)
for x in D.values():groups[x.get('sequence')].append(x)
a=[]
for s,v in groups.items():
 v.sort(key=lambda x:x['captured_at']);dt=datetime.datetime.fromtimestamp(v[0]['captured_at']/1000,datetime.timezone.utc)+datetime.timedelta(hours=8);day=7<=dt.hour<17
 xy=[x['computed_geometry']['coordinates'] for x in v if x.get('computed_geometry')]
 if not xy:continue
 a.append({'sequence':s,'count':len(v),'localCaptureTime':dt.strftime('%Y-%m-%d %H:%M'),'dayCandidate':day,'panoCount':sum(x.get('is_pano',False) for x in v),'width':v[0].get('width'),'bounds':[min(x[0] for x in xy),min(x[1] for x in xy),max(x[0] for x in xy),max(x[1] for x in xy)]})
a.sort(key=lambda x:-x['count']);(p/'summary-1342-public.json').write_text(json.dumps({'uniqueMetadata':len(D),'sequences':a,'limits':'Time-of-day inferred from UTC+8 capture timestamps, not visual lighting. Coordinates are provider metadata; no source has been downloaded or confirmed as suitable for training.'},indent=2));print('day groups',[(x['sequence'],x['count'],x['localCaptureTime'],x['panoCount'],x['bounds']) for x in a if x['dayCandidate']],flush=True)
