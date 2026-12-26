"""Acquire selected Wikimedia Commons original-resolution files with
explicit redistribution-compatible licenses for the Shanghai journey.
Store exact file metadata/credit/license/date and checksums, separate
license-bound source material from public code. Historic images do not
establish current interiors or terminal conditions. No unlicensed media.
"""
import json,urllib.request,urllib.parse,hashlib,re,time
from pathlib import Path
from PIL import Image
from html import unescape
p=Path('quality-pilot-387/journey-expansion-1493/licensed-reference-1495');p.mkdir(exist_ok=True)
items=[
 ('pearl_glass_down','Oriental Pearl Tower - Glass Floor View.JPG','259m downward structural visibility; historic 2014'),
 ('pearl_glass_annulus','Oriental Pearl Tower Observation Deck.jpg','259m floor panels/barriers; historic 2009'),
 ('pearl_day_skyline','Lujiazui financial district from Oriental Pearl Tower (October 1st 2022).jpg','2022 aerial landmark reference'),
 ('pearl_sightseeing_floor','Oriental pearl tower, Shanghai. Sightseeing Floor.jpg','2019 observation floor, not verified current'),
 ('pearl_lobby','Lobby of Oriental Pearl Tower, Shanghai.jpg','historic elevator shaft reference, not verified current layout'),
 ('pearl_pedestrian_ring','Lujiazui Roundabout and Oriental Pearl Tower 20251126.jpg','2025 exterior/elevated bridge'),
 ('shanghai_118f_interior','Shanghai Tower Aussichtsplattform.jpg','118F interior reference, verify current furnishings'),
 ('shanghai_118f_view','View on the observatory level of Shanghai Tower.jpg','118F south-facing city reference'),
 ('ferry_west_entry','上海外滩金陵东路渡口.jpg','2022 shore entry; pre-2026 pontoon replacement'),
 ('ferry_east_entry','陆家嘴东昌路渡口.jpg','2022 shore entry; pre-2026 pontoon replacement'),
 ('ferry_legacy_ext','上海外滩黄浦江渡轮.jpg','2022 legacy boat; do not mislabel as current new electric ferry'),
 ('ferry_legacy_interior','上海外滩黄浦江渡轮内部.jpg','2022 legacy interior; not current electric ferry')]
h={'User-Agent':'BundReconstructionProject/1.0 (licensed Wikimedia Commons source acquisition; offline research)','Accept':'application/json'}
def query(titles):
 u='https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode({'action':'query','titles':'|'.join('File:'+x for x in titles),'prop':'imageinfo','iiprop':'url|size|sha1|mime|extmetadata','format':'json','formatversion':2})
 with urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=40)as r:return json.load(r)
def clean(x):return unescape(re.sub('<[^>]+>','',x or '')).strip()
Q={};errs=[];rows=[]
for off in range(0,len(items),4):
 try:
  q=query([i[1]for i in items[off:off+4]])
  for row in q['query']['pages']:Q[row['title'].removeprefix('File:').casefold()]=row
 except Exception as e:errs.append({'batch':off,'error':type(e).__name__});print('metadata batch',off,type(e).__name__,flush=True)
for key,title,role in items:
 row=Q.get(title.casefold())
 if not row or not row.get('imageinfo'):rows.append({'key':key,'title':title,'role':role,'status':'metadata unavailable'});continue
 i=row['imageinfo'][0];m=i.get('extmetadata',{});val=lambda k:clean(m.get(k,{}).get('value',''));lic=val('LicenseShortName');url=val('LicenseUrl');credit=val('Artist')or val('Credit');source=i.get('descriptionurl')
 if not ('CC0' in lic or 'CC BY ' in lic or 'CC BY-SA ' in lic):rows.append({'key':key,'title':title,'sourcePage':source,'status':'license not verified compatible','license':lic,'role':role});continue
 f=p/(key+('.png'if i.get('mime')=='image/png'else'.jpg'))
 try:
  if not f.exists() or f.stat().st_size!=i['size']:
   req=urllib.request.Request(i['url'],headers={'User-Agent':h['User-Agent']})
   with urllib.request.urlopen(req,timeout=70)as r:body=r.read()
   assert len(body)==i['size'];f.write_bytes(body)
  data=f.read_bytes()
  with Image.open(f)as im:im.verify()
  with Image.open(f)as im:W,H=im.size
  assert [W,H]==[i['width'],i['height']]
  rows.append({'key':key,'title':title,'sourcePage':source,'license':lic,'licenseURL':url,'creatorCredit':credit,'date':val('DateTimeOriginal')or val('DateTime'),'role':role,'file':f.name,'width':W,'height':H,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'status':'original validated'})
  print('licensed original',key,W,H,lic,len(data),flush=True)
 except Exception as e:rows.append({'key':key,'title':title,'sourcePage':source,'license':lic,'status':'download failed','error':type(e).__name__,'role':role});print('download',key,type(e).__name__,flush=True)
 (p/'references-1495-public.json').write_text(json.dumps({'sources':rows,'metadataErrors':errs,'limits':'Approved-license originals; date differences matter, no current dimension or model accuracy claim. Share-alike derivatives must retain applicable license/credit; no raw public repository upload.'},indent=2))
 time.sleep(.4)
print('originals',sum(x['status']=='original validated'for x in rows),flush=True)
