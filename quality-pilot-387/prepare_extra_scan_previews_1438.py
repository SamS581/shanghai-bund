"""Review public CC BY 4.0 *rendered scan previews*, not rig photos or
demographic metadata. HSRD-100 has 100 poses of only ten subjects, all
already represented; this extends activity/pose diversity, not unique
people. Use safe manifest fields and only clothed models after visual
review. No capture of Shanghai identities.
"""
import json,urllib.request,concurrent.futures,io,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/assets/hsrd-1438');p.mkdir(exist_ok=True);base='https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main/';headers={'User-Agent':'Mozilla/5.0'}
def get(url):
 with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=90) as r:return r.read()
data=get(base+'manifest/poses.jsonl');rows=[]
used={'HSR0015-Body-015','HSR0023-Body-054','HSR0027-Body-006','HSR0028-Body-052','HSR0040-Body-012','HSR0042-Body-018','HSR0081-Body-004','HSR0102-Body-019','HSR0112-Body-044','HSR0161-Body-006','HSR0015-Body-009','HSR0028-Body-010','HSR0040-Body-023','HSR0042-Body-007','HSR0112-Body-007','HSR0161-Body-012'}
for line in data.splitlines():
 q=json.loads(line);rows.append({'poseId':q['pose_id'],'lod2':q['files']['lod2'],'heightM':float(q['height'])/100,'alreadyUsed':q['pose_id'] in used})
assert len(rows)==100;rows.sort(key=lambda q:q['poseId']);(p/'manifest-safe-1438.json').write_text(json.dumps(rows,indent=2)); del data
def run(q):
 id=q['poseId'];f=p/(id+'-preview-small.jpg')
 if f.exists():return id
 data=get(base+'preview/'+id+'-Cover.jpg');a=Image.open(io.BytesIO(data)).convert('RGB');a.thumbnail((420,280));a.save(f,quality=90);return id
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
 for f in concurrent.futures.as_completed([ex.submit(run,q) for q in rows]):
  try:print('preview',f.result(),flush=True)
  except Exception as e:print('failed preview',str(e)[:160],flush=True)
for i in range(0,len(rows),20):
 sub=rows[i:i+20];im=Image.new('RGB',(4*420,5*303),'#222');d=ImageDraw.Draw(im)
 for k,q in enumerate(sub):
  f=p/(q['poseId']+'-preview-small.jpg');x=(k%4)*420;y=(k//4)*303
  if f.exists():im.paste(Image.open(f),(x,y))
  d.text((x+3,y+282),q['poseId']+(' | EXISTING' if q['alreadyUsed'] else ''),fill='#83e6a3' if q['alreadyUsed'] else 'white')
 im.save(p/f'pose-review-{i//20+1:02d}-private.jpg',quality=90)
rep={'sourcePage':'https://huggingface.co/datasets/digitalrealitylab/HSRD-100','license':'CC BY 4.0','credit':'3D scans by Digital Reality Lab (www.digitalrealitylab.com), adapted from HSRD-100.','availablePoseIds':len(rows),'previousUsedPoses':sum(q['alreadyUsed'] for q in rows),'previewFiles':len(list(p.glob('*-preview-small.jpg'))),'limits':'Public rendered scan covers only, no actual Shanghai pedestrian source images, rig photos or demographic data; library has ten scan subjects, extra poses increase pose diversity only.'};(p/'preview-review-1438-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
