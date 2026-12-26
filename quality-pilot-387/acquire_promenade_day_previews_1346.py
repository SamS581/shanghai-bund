"""Inspect thumbnails of additional public daytime Bund candidate captures.
Predeclare every fifth candidate as reserve; never download known frozen
public holdout IDs for training. Preview only; no image admitted to the scene
before actual coverage and licensing verification. Token via environment."""
import os,json,urllib.request,urllib.parse,hashlib,datetime,concurrent.futures
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104');d=p/'day-coverage-1342';o=d/'previews-1346';o.mkdir(exist_ok=True);J=json.load(open(d/'metadata-1342-private.json'));M={q['id']:q for r in J['cells'] for q in r['data']};orig={q['id'] for q in json.load(open(p/'original-day-ground-1334/manifest-private.json'))};hold={str(q.get('photoId','')).removeprefix('public-') for q in json.load(open('private-day-holdout/manifest.json'))['views'] if q['role']=='holdout'};assert hold
seqs=['BFekPZSqLA0GmTNhfnj782','NBjo5qmOc3UJ1fQiMrVYPR','WpXS19YlATB6JeGqiaHNFw','ngryiPGoHZcmv371ITlxqt','7F2LKqXtMi4dwEIcuyV5mC','tmkhAMpKvRjeQYzUZIrOfP','16dcUbRevSz0NBMAxp3XmY','9YZ0NwX7gzElhdDpJVO58U','lH2tZPg83o0RcSBv5kTrjf']
selected=[];group=[]
for s in seqs:
 v=sorted([q for q in M.values() if q.get('sequence')==s and q['id'] not in orig|hold and q.get('computed_geometry')],key=lambda x:x['captured_at'])
 if not v:continue
 if s==seqs[0]:
  v=[q for q in v if 31.2368<=q['computed_geometry']['coordinates'][1]<=31.2416 and 121.4847<=q['computed_geometry']['coordinates'][0]<=121.4874];n=10
 else:n=5 if s in seqs[:4] else 2
 if not v:continue
 # Frozen sampling from the entire chronological sequence before inspecting.
 idx=sorted({round(i*(len(v)-1)/max(n-1,1)) for i in range(min(n,len(v)))})
 for i in idx:
  q=v[i];selected.append((s,i,q,'appearance-reserve' if i%5==2 else 'train-candidate'))
 group.append({'sequence':s,'eligibleUnseenMetadata':len(v),'previewCount':len(idx)})
T=os.environ['MAPILLARY_READ_TOKEN']
def get(u,auth=False):
 h={'User-Agent':'Bund-reconstruction-research/1.0'}
 if auth:h['Authorization']='OAuth '+T
 with urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=45) as r:return r.read()
def one(z):
 s,i,q,role=z;id=q['id']
 try:
  m=json.loads(get('https://graph.mapillary.com/'+id+'?'+urllib.parse.urlencode({'fields':'id,sequence,creator,width,height,camera_type,camera_parameters,captured_at,computed_geometry,computed_altitude,computed_rotation,computed_compass_angle,thumb_1024_url'}),True));url=m.pop('thumb_1024_url');b=get(url);fn=o/(id+'.jpg');fn.write_bytes(b);im=Image.open(fn);im.verify()
  return {'sequence':s,'sourceIndex':i,'id':id,'role':role,'file':fn.name,'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'metadata':m,'license':'Mapillary CC BY-SA 4.0'}
 except Exception as e:return {'sequence':s,'sourceIndex':i,'id':id,'role':role,'error':type(e).__name__}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:rows=list(e.map(one,selected))
(o/'manifest-preview-1346-private.json').write_text(json.dumps(rows,indent=2));rows0=[q for q in rows if 'file' in q]
for k in range(0,len(rows0),12):
 part=rows0[k:k+12];C=Image.new('RGB',(1000,265*((len(part)+3)//4)),'#222');dr=ImageDraw.Draw(C)
 for i,q in enumerate(part):
  im=Image.open(o/q['file']).convert('RGB');im.thumbnail((250,230));x=i%4*250;y=i//4*265;C.paste(im,(x,y));dr.text((x+3,y+231),q['sequence'][:5]+' '+str(q['sourceIndex'])+' '+q['role'][:7],fill='white');dr.text((x+3,y+247),q['id'],fill='white')
 C.save(o/f'contact-{k//12:02d}-1346-private.jpg',quality=88)
rep={'groups':group,'successfulPreviewImages':len(rows0),'failed':len(rows)-len(rows0),'sourceRoles':{'train-candidate':sum(r['role']=='train-candidate' for r in rows0),'appearance-reserve':sum(r['role']=='appearance-reserve' for r in rows0)},'limits':'Previews only, capture-date/time metadata candidates. No scene admission; inspect actual content and camera geometry. Previously frozen day training and heldouts excluded.'};(o/'preview-1346-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
