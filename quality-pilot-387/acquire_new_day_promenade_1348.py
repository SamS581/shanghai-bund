"""Acquire original-resolution new actual promenade photos from the two
visually confirmed pedestrian 2025 sequences. Known six training originals
and four existing public whole-photo holdouts excluded. Reserve every fifth
chronological new view before camera/appearance fitting. Previewed scenes
are suitable for candidate inspection only; no exact pose or stereo claim."""
from pathlib import Path
import json,hashlib,os,urllib.request,urllib.parse,concurrent.futures
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104');d=p/'day-coverage-1342';out=d/'promenade-original-1348';out.mkdir(exist_ok=True);J=json.load(open(d/'metadata-1342-private.json'));M={q['id']:q for r in J['cells'] for q in r['data']};orig={q['id'] for q in json.load(open(p/'original-day-ground-1334/manifest-private.json'))};hold={str(q.get('photoId','')).removeprefix('public-') for q in json.load(open('private-day-holdout/manifest.json'))['views'] if q['role']=='holdout'};preview=json.load(open(d/'previews-1346/manifest-preview-1346-private.json'));preserve={q['id'] for q in preview if q['role']=='appearance-reserve'}
seqs=['WpXS19YlATB6JeGqiaHNFw','16dcUbRevSz0NBMAxp3XmY'];tasks=[]
for s in seqs:
 v=sorted([q for q in M.values() if q.get('sequence')==s and q['id'] not in orig|hold],key=lambda x:x['captured_at'])
 for i,q in enumerate(v):
  role='appearance-reserve' if i%5==2 or q['id'] in preserve else 'train-candidate';tasks.append((s,i,q,role))
assert len(tasks)==18 and not ({q['id'] for _,_,q,_ in tasks}&(orig|hold))
T=os.environ['MAPILLARY_READ_TOKEN']
def get(u,auth=False):
 h={'User-Agent':'Bund-reconstruction-research/1.0'}
 if auth:h['Authorization']='OAuth '+T
 with urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=65) as r:return r.read()
def one(z):
 s,i,q,role=z;id=q['id']
 try:
  m=json.loads(get('https://graph.mapillary.com/'+id+'?'+urllib.parse.urlencode({'fields':'id,sequence,creator,width,height,camera_type,camera_parameters,captured_at,computed_geometry,computed_altitude,computed_rotation,computed_compass_angle,thumb_original_url'}),True));url=m.pop('thumb_original_url');b=get(url);f=out/(id+'.jpg');f.write_bytes(b);im=Image.open(f);assert im.size==(m['width'],m['height']);im.verify()
  print(s[:5],i,role,id,m['width'],m['height'],flush=True)
  return {'sequence':s,'sourceIndex':i,'id':id,'role':role,'file':f.name,'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'size':[m['width'],m['height']],'metadata':m,'license':'Mapillary / '+m.get('creator',{}).get('username','contributor')+' CC BY-SA 4.0'}
 except Exception as e:return {'sequence':s,'sourceIndex':i,'id':id,'role':role,'error':type(e).__name__}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:rows=list(e.map(one,tasks))
(out/'manifest-original-1348-private.json').write_text(json.dumps(rows,indent=2));valid=[q for q in rows if 'file' in q]
for k in range(0,len(valid),9):
 part=valid[k:k+9];C=Image.new('RGB',(1080,295*((len(part)+2)//3)),'#222');dr=ImageDraw.Draw(C)
 for i,q in enumerate(part):
  im=Image.open(out/q['file']).convert('RGB');im.thumbnail((360,270));x=i%3*360;y=i//3*295;C.paste(im,(x,y));dr.text((x+4,y+271),q['sequence'][:5]+' '+str(q['sourceIndex'])+' '+q['role']+' '+q['id'],fill='white')
 C.save(out/f'original-contact-{k//9:02d}-1348-private.jpg',quality=91)
rep={'newOriginalImagesVerified':len(valid),'trainCandidates':sum(x['role']=='train-candidate' for x in valid),'appearanceReserves':sum(x['role']=='appearance-reserve' for x in valid),'allNewBytes':sum(x['bytes'] for x in valid),'dimensions':sorted({tuple(x['size']) for x in valid}),'sequences':seqs,'limits':'Original photo bytes/dimensions and candidate role verified only. Exact camera poses, scene content and geometry corroboration still required. New reserves remain excluded from all appearance training.'};(out/'acquisition-1348-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
