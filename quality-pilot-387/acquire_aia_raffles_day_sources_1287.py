"""Limited fresh December/November 2026 Mapillary 4032px source candidate
acquisition for real daylight AIA/Raffles façades. Explicit whole-photo
reserves and original image checksum validation; do not infer visibility
until visual inspection. Token in environment only."""
from pathlib import Path
import os,json,urllib.request,urllib.parse,hashlib
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214');d=p/'aia-raffles-day-1287';d.mkdir(exist_ok=True)
ids=[('1159067326965807','AIA','train-candidate'),('1179505654901721','AIA','holdout'),('1206844298587494','AIA','train-candidate'),('1801031701123420','AIA','train-candidate'),('1850790609282162','AIA','train-candidate'),('1384900323530139','Raffles','train-candidate'),('970505165828839','Raffles','holdout'),('1723556189437664','Raffles','train-candidate'),('1857562262337209','Raffles','train-candidate')]
T=os.environ['MAPILLARY_READ_TOKEN']
def get(u,auth=False):return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Bund-reconstruction-research/1.0',**({'Authorization':'OAuth '+T} if auth else {})}),timeout=60).read()
def one(q):
 id,target,role=q;u='https://graph.mapillary.com/'+id+'?'+urllib.parse.urlencode({'fields':'id,sequence,geometry,computed_geometry,computed_rotation,computed_altitude,camera_type,camera_parameters,width,height,captured_at,creator,thumb_original_url'});m=json.loads(get(u,True));link=m.pop('thumb_original_url');b=get(link);f=d/(id+'.jpg');f.write_bytes(b);im=Image.open(f);assert im.size==(m['width'],m['height']);im.verify();return {'id':id,'target':target,'role':role,'file':f.name,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'metadata':m,'license':'Mapillary imagery CC BY-SA 4.0'}
with ThreadPoolExecutor(max_workers=3) as e:rows=list(e.map(one,ids))
(d/'manifest-private.json').write_text(json.dumps(rows,indent=2));print('verified',len(rows),sum(q['bytes'] for q in rows))
im=Image.new('RGB',(1500,420*3),'#222');dr=ImageDraw.Draw(im)
for i,q in enumerate(rows):
 pic=Image.open(d/q['file']).convert('RGB');pic.thumbnail((490,385));x=i%3*500;y=i//3*420;im.paste(pic,(x,y));dr.text((x+5,y+392),q['target']+' '+q['role']+' '+q['id'],fill='white')
im.save(d/'contact-grid-private.jpg',quality=93)
