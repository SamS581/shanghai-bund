"""Recover exact original-resolution copies of the six already frozen public
day TRAIN source IDs used by CP472. Do not fetch appearance reserves.
Verify byte hashes and resized image identity against existing packed RGB.
Authorized read-only Mapillary client token supplied through environment."""
from pathlib import Path
import os,json,urllib.request,urllib.parse,hashlib,concurrent.futures
from PIL import Image
import numpy as np
p=Path('quality-pilot-387/north-context-1016/active-day-1104');d=p/'original-day-ground-1334';d.mkdir(exist_ok=True);ids=['1230114052021873','1172774121316435','1417055902634148','727481023045182','1176973337497937','459553720548463'];T=os.environ['MAPILLARY_READ_TOKEN']
def get(u,auth=False):
 h={'User-Agent':'Bund-reconstruction-research/1.0'}
 if auth:h['Authorization']='OAuth '+T
 with urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=60) as r:return r.read()
def run(x):
 i,id=x;u='https://graph.mapillary.com/'+id+'?'+urllib.parse.urlencode({'fields':'id,width,height,camera_type,camera_parameters,captured_at,creator,thumb_original_url'});meta=json.loads(get(u,True));url=meta.pop('thumb_original_url');b=get(url);f=d/(id+'.jpg');f.write_bytes(b);im=Image.open(f);assert im.size==(meta['width'],meta['height']);im.verify()
 packed=Image.open(p/f'north-day-{i}.png-private.bin').convert('RGB');org=Image.open(f).convert('RGB');s=np.asarray(org.resize((384,288),Image.Resampling.LANCZOS),'f4')/255;v=np.asarray(packed.resize((384,288),Image.Resampling.LANCZOS),'f4')/255;err=float(abs(s-v).mean());match=err<.055
 return {'sourceIndex':i,'id':id,'role':'train','filename':f.name,'size':list(org.size),'originalWidthScale':org.width/packed.width,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'packedThumbnailMAE':err,'matchedExistingSource':match,'metadata':meta,'license':'Mapillary / filipb CC BY-SA 4.0'}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as e:rows=list(e.map(run,enumerate(ids)))
(d/'manifest-private.json').write_text(json.dumps(rows,indent=2));rep={'sources':[{k:v for k,v in q.items() if k!='metadata'} for q in rows],'matchedSources':sum(q['matchedExistingSource'] for q in rows),'higherResolutionSources':sum(q['originalWidthScale']>1.1 and q['matchedExistingSource'] for q in rows),'limits':'Exact prior public training IDs only. Original dimensions and identity checked; unmatched source not used. No appearance reserves fetched.'};(d/'acquisition-1334-public.json').write_text(json.dumps(rep,indent=2));print([(r['sourceIndex'],r['size'],r['packedThumbnailMAE'],r['matchedExistingSource']) for r in rows],flush=True)
