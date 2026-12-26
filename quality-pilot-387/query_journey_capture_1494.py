"""Read-only Mapillary source metadata inventory for connected journey.
No image acquisition and no creator identity inference. Token provided
through environment only, never written to files/logs. Query targeted
route stations, not citywide crawling. Compare capture dates around
Oct/Nov 2026 pier replacements, separate day/dusk/night estimates.
"""
import os,json,urllib.request,urllib.parse,time,datetime,collections,math
from pathlib import Path
p=Path('quality-pilot-387/journey-expansion-1493');o=p/'capture-inventory-1494';o.mkdir(exist_ok=True);G=json.load(open(p/'journey-map-plan-1493-public.json'));T=os.environ['MAPILLARY_READ_TOKEN'];A=G['anchors']
F='id,sequence,geometry,computed_geometry,computed_compass_angle,captured_at,is_pano,width,height'
def get(path,params):
 u='https://graph.mapillary.com/'+path+'?'+urllib.parse.urlencode(params);h={'Authorization':'OAuth '+T,'User-Agent':'Bund-reconstruction-research/1.0'}
 with urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=40)as r:return json.load(r)
# Localized cells covering main geographic stages, not claimed as full
# source coverage or access inside restricted terminals/towers.
regions=[
 ('west-extension-upper',31.23635,121.48740,.0011),('west-extension-middle',31.23565,121.48805,.0011),('west-jinling-terminal',31.23472,121.48875,.0010),
 ('west-fuxing-terminal',31.22518,121.49974,.0010),
 ('east-dongchang-terminal',31.23195,121.49888,.0010),('east-waterfront-south',31.23295,121.49857,.0011),
 ('east-waterfront-1',31.23415,121.49725,.0011),('east-waterfront-2',31.23530,121.49685,.0011),('east-waterfront-3',31.23625,121.49595,.0011),('east-waterfront-4',31.23735,121.49545,.0011),
 ('east-waterfront-museum',31.23840,121.49475,.0011),('pearl-ring',31.24015,121.49605,.0010),('pearl-plaza',31.24145,121.49540,.0010),
 ('lujiazui-footbridge-mid',31.23850,121.49820,.0011),('lujiazui-footbridge-jinmao',31.23705,121.50000,.0011),('shanghai-tower-entrance',31.23575,121.50125,.0010)]
results=[]
for name,lat,lon,w in regions:
 bbox=f'{lon-w/2},{lat-w/2},{lon+w/2},{lat+w/2}'
 try:
  r=get('images',{'fields':F,'bbox':bbox,'limit':500,'start_captured_at':'2024-01-01T00:00:00Z'})
  v=r.get('data',[]);results.append({'region':name,'bbox':bbox,'data':v,'more':bool(r.get('paging',{}).get('next'))});print(name,len(v),bool(r.get('paging',{}).get('next')),flush=True)
 except Exception as e:results.append({'region':name,'bbox':bbox,'error':type(e).__name__,'data':[]});print(name,type(e).__name__,flush=True)
 (o/'metadata-1494-private.json').write_text(json.dumps({'regions':results},indent=2))
unique={x['id']:x for r in results for x in r['data']};groups=collections.defaultdict(list)
for q in unique.values():groups[q.get('sequence')].append(q)
seq=[]
for k,v in groups.items():
 v.sort(key=lambda q:q['captured_at']);d=datetime.datetime.fromtimestamp(v[0]['captured_at']/1000,datetime.timezone.utc)+datetime.timedelta(hours=8);xy=[q.get('computed_geometry',q.get('geometry',{})).get('coordinates')for q in v];xy=[x for x in xy if x];regions0=[r['region']for r in results if any(x['id'] in {q['id']for q in v}for x in r['data'])]
 if not xy:continue
 seq.append({'sequence':k,'count':len(v),'localTime':d.strftime('%Y-%m-%d %H:%M'),'inferredLighting':'day' if 7<=d.hour<17 else ('twilight' if 17<=d.hour<19 else 'night'),'panoCount':sum(q.get('is_pano',False)for q in v),'maxWidth':max([q.get('width')or 0 for q in v]),'bounds':[min(x[0]for x in xy),min(x[1]for x in xy),max(x[0]for x in xy),max(x[1]for x in xy)],'regions':regions0})
row=[]
for r in results:
 v=r['data'];row.append({'region':r['region'],'count':len(v),'panoCount':sum(q.get('is_pano',False)for q in v),'postNov12_2026':sum(q.get('captured_at',0)>=1794441600000 for q in v),'more':r.get('more',False),'error':r.get('error')})
seq.sort(key=lambda q:-q['count']);rep={'regions':row,'uniqueMetadata':len(unique),'sequences':seq,'license':'Mapillary user imagery CC BY-SA 4.0 per service terms; verify usage and attribution at acquisition; no images downloaded in this inventory.','limits':'Targeted metadata cells, time-of-day heuristic not actual lighting. Nonzero counts do not certify usable images or route coverage. Captures pre/post maintenance need separate review; no indoor or ferry source claim.'};(o/'summary-1494-public.json').write_text(json.dumps(rep,indent=2));print('summary',len(unique),len(seq),flush=True)
