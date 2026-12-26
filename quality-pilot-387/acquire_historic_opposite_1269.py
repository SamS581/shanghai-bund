"""Download a limited 2017 opposite-bank Mapillary 360 reference subset.
Only historic architecture is reusable as stable geometry evidence; not
modern shoreline, people, skyline, or current lighting. Preserve full
holdout separation and source metadata. Access token only through process
environment and never written to files or logs."""
import os,json,urllib.request,urllib.parse,hashlib
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
p=Path('quality-pilot-387/north-context-mapillary-1214');d=p/'historic-opposite-1269';d.mkdir(exist_ok=True);J=json.load(open(p/'waterfront-query-1243-private.json'))[0];Q=sorted([q for q in J['data'] if q.get('is_pano') and q['sequence']=='v8i39MGCW-sGqenFq-omyw'],key=lambda q:q['captured_at']);assert len(Q)==62
selected=[(i,Q[i], 'holdout' if i in (14,47) else 'train-candidate') for i in [0,7,14,21,28,35,42,47,54,61]]
token=os.environ['MAPILLARY_READ_TOKEN']
def fetch(url,headers=None):
 return urllib.request.urlopen(urllib.request.Request(url,headers=headers or {'User-Agent':'Bund-reconstruction-research/1.0'}),timeout=50).read()
def one(z):
 i,q,role=z;id=q['id'];m=json.loads(fetch('https://graph.mapillary.com/'+str(id)+'?'+urllib.parse.urlencode({'fields':'id,sequence,geometry,computed_geometry,computed_rotation,computed_altitude,camera_type,camera_parameters,width,height,captured_at,creator,thumb_original_url'}),{'Authorization':'OAuth '+token,'User-Agent':'Bund-reconstruction-research/1.0'}));u=m.pop('thumb_original_url');fn=d/(str(id)+'.jpg');b=fetch(u);fn.write_bytes(b)
 im=Image.open(fn);assert im.size==(m['width'],m['height']),(id,im.size,m['width'],m['height']);im.verify()
 return {'index':i,'id':id,'role':role,'file':fn.name,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'metadata':m,'sourceLicense':'Mapillary imagery CC BY-SA 4.0','limitations':'Camera survey from 2017; present-day differences not evidence of current architecture or lighting.'}
with ThreadPoolExecutor(max_workers=3) as e:rows=list(e.map(one,selected))
(d/'manifest-private.json').write_text(json.dumps(rows,indent=2));print('Verified historic opposite-bank panoramas',len(rows),sum(z['bytes'] for z in rows))
