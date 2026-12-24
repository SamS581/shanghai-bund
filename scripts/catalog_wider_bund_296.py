"""Read-only candidate acquisition inventory from the Mapillary API.
Only coordinates, timestamps and public IDs; never save token or signed URLs.
Broader west-of-promenade survey to locate laterally distinct static surfaces.
"""
import os,json,time,math,datetime
from urllib.parse import urlencode,urlparse,parse_qs
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from pathlib import Path
token=os.environ['MAPILLARY_CLIENT_TOKEN']
root='https://graph.mapillary.com/images'
fields='id,geometry,computed_geometry,computed_compass_angle,camera_type,captured_at,width,height,sequence'
# Small overlapping query strips spanning the public road and promenade.
boxes=[(121.4828,31.2359,121.4862,31.2393),(121.4830,31.2392,121.4869,31.2425),(121.4837,31.2424,121.4881,31.2451)]
result={}
for box in boxes:
 params={'bbox':','.join(map(str,box)),'fields':fields,'limit':1000}
 for page in range(5):
  req=Request(root+'?'+urlencode(params),headers={'Authorization':'OAuth '+token,'Accept':'application/json'})
  try:
   with urlopen(req,timeout=35) as r:data=json.load(r)
  except HTTPError as e:print('HTTP',e.code,flush=True);break
  except Exception as e:print('Network',type(e).__name__,flush=True);break
  rows=data.get('data',[])
  for row in rows:result[str(row['id'])]=row
  print('bbox',box,'page',page,'rows',len(rows),'total',len(result),flush=True)
  cur=data.get('paging',{}).get('cursors',{}).get('after')
  if not data.get('paging',{}).get('next') or not cur or not rows:break
  params['after']=cur;time.sleep(.4)
Path('wider-mapillary-catalog-296.json').write_text(json.dumps({'source':'Mapillary official public image metadata; positions may have registration errors; candidate only', 'rows':list(result.values())},indent=2))
