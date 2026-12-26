"""Acquire ORIGINAL 7680×3840 panoramas for newly discovered November
2026 west extension and Pearl Ring sequences. Freeze whole-photo
reserve roles before acquisition. Original provider capture poses with
license ledger; do not claim calibrated geometry or interior coverage
before validation. Token environment only; raw photos remain private.
"""
import json,os,urllib.request,urllib.parse,concurrent.futures,hashlib,time
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/journey-expansion-1493');out=p/'original-panoramas-1497';out.mkdir(exist_ok=True);J=json.load(open(p/'capture-inventory-1494/metadata-1494-private.json'));M={q['id']:q for r in J['regions']for q in r['data']};old={q['id']for q in json.load(open('capture/poses.json'))['poses']};seqs=['IQpKGHf2E0LPNCTrkDoi48','y8tgVQZH7P5xe9XYdcmiGR','r2KyS04ZVvRltxAJsOonIe'];tasks=[]
for s in seqs:
 v=sorted([q for q in M.values()if q['sequence']==s and q.get('is_pano')and q['id']not in old],key=lambda q:q['captured_at'])
 for i,q in enumerate(v):
  role='appearance-reserve'if i%5==2 else 'train-candidate';tasks.append({'sequence':s,'sourceIndex':i,'id':q['id'],'role':role})
assert len(tasks)==170 and len({q['id']for q in tasks})==170
(out/'predeclared-roles-1497-private.json').write_text(json.dumps(tasks,indent=2))
T=os.environ['MAPILLARY_READ_TOKEN']
def get(u,auth=False):
 h={'User-Agent':'Bund-reconstruction-research/1.0'}
 if auth:h['Authorization']='OAuth '+T
 with urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=65)as r:return r.read()
def one(t):
 id=t['id'];f=out/(id+'.jpg');mf=out/(id+'-metadata-private.json')
 if f.exists()and mf.exists():
  try:
   q=json.load(open(mf));b=f.read_bytes();assert hashlib.sha256(b).hexdigest()==q['sha256'];return q
  except:pass
 for attempt in range(2):
  try:
   m=json.loads(get('https://graph.mapillary.com/'+id+'?'+urllib.parse.urlencode({'fields':'id,sequence,creator,width,height,camera_type,camera_parameters,captured_at,computed_geometry,computed_altitude,computed_rotation,computed_compass_angle,thumb_original_url'}),True));url=m.pop('thumb_original_url');b=get(url)
   tmp=f.with_suffix('.part');tmp.write_bytes(b)
   with Image.open(tmp)as im:assert im.size==(m['width'],m['height'])==(7680,3840);im.verify()
   tmp.replace(f);q={**t,'file':f.name,'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'size':[m['width'],m['height']],'metadata':m,'license':'Mapillary / '+m.get('creator',{}).get('username','contributor')+' CC BY-SA 4.0'};mf.write_text(json.dumps(q,indent=2));print('original verified',t['sequence'][:5],t['sourceIndex'],t['role'],len(b),flush=True);return q
  except Exception as e:
   if attempt==1:return {**t,'error':type(e).__name__}
   time.sleep(1)
results=[];ds={}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:
 for v in e.map(one,tasks):
  results.append(v);good=[q for q in results if 'file'in q];ds={'verified':len(good),'planned':len(tasks),'train':sum(q['role']=='train-candidate'for q in good),'reserve':sum(q['role']=='appearance-reserve'for q in good),'bytes':sum(q['bytes']for q in good),'failed':len(results)-len(good)}
  if len(results)%5==0 or len(results)==len(tasks):
   (out/'manifest-original-1497-private.json').write_text(json.dumps(results,indent=2));(out/'acquisition-1497-progress-public.json').write_text(json.dumps(ds,indent=2));print('progress',ds,flush=True)
rep={**ds,'sequences':seqs,'limits':'Original provider bytes and pose metadata, predeclared whole-photo reserves only. Image suitability, cross-sequence and world-frame registration remain unvalidated. No new walkable scene.'};(out/'acquisition-1497-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
