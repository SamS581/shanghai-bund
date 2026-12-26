"""Acquire explicitly reused Commons stills; preserve original bytes, never audio."""
import urllib.request,urllib.parse,json,concurrent.futures,io,re,hashlib,html,os,time
from pathlib import Path
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent; SRC=D/'source-private';SRC.mkdir(exist_ok=True)
first=[(f'june30_{i}',f'Shanghai, 30 June 2024 ({i}).jpg') for i in [163,164,165,166,167,168,169,170,171,172,173,174,176,177,178,179,180,181,182]]
first+=[('pearl_20240630','Oriental Pearl Tower, 30 June 2024.jpg')]
first+=[(f'june29_{i}',f'Shanghai, 29 June 2024 ({i}).jpg') for i in [44,45,48,49,50,51,52]]
first+=[('apple_20251126','Apple Store Pudong 20251126.jpg'),('apple_20251126_ii','Apple Store Pudong 20251126 (II).jpg'),('ifc_apple_20251126','Shanghai IFC and Apple Store Pudong 20251126.jpg'),('taiping_20251126','Taiping Financial Tower 20251126.jpg'),('three_towers_20251126','Shanghai Tower, Shanghai World Financial Center and Jin Mao Tower 20251126.jpg')]
first+=[(f'metro_exit_{i}_2025',f'Exit {i} of Lujiazui Station in Shanghai 2025.jpg') for i in ['6','7','8','9A','9B','10']]
first+=[('pudong_20260723','Pudong Lujiazui (2).jpg'),('pearl_night_20260418_2','Oriental Pearl Tower at night 20260418 (2).jpg'),('pearl_night_20260418_5','Oriental Pearl Tower at night 20260418 (5).jpg'),('swfc_night_20260418','Shanghai World Financial Center at night 20260418.jpg'),('shanghai_tower_night_20260418_2','Shanghai Tower at night 20260418 (2).jpg'),('ifc_night_20260418_1','Shanghai IFC with Shanghai Tower at background 20260418 (1).jpg'),('ifc_night_20260418_2','Shanghai IFC with Shanghai Tower at background 20260418 (2).jpg'),('ifc_night_20260418_3','Shanghai IFC with Shanghai Tower at background 20260418 (3).jpg'),('boc_night_20260418','Bank of China Tower Shanghai at night 20260418.jpg')]
ua={'User-Agent':'Shanghai walking reconstruction source acquisition (licensed originals)'}
def fetch(url,timeout=45):
 req=urllib.request.Request(url,headers=ua)
 with urllib.request.urlopen(req,timeout=timeout) as r:return r.read()
def clean(s):return html.unescape(re.sub('<[^>]*>','',s or '')).strip()
def getmeta(batch):
 p={'action':'query','titles':'|'.join('File:'+t for k,t in batch),'prop':'imageinfo','iiprop':'extmetadata|size|url|sha1','format':'json'}
 q=json.loads(fetch('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(p)))
 return {b['title'][5:]:b.get('imageinfo',[{}])[0] for b in q.get('query',{}).get('pages',{}).values()}
meta={}
for pos in range(0,len(first),10):
 try:meta.update(getmeta(first[pos:pos+10]));print('meta',pos,len(meta),flush=True)
 except Exception as e:print('metadata failed',pos,str(e),flush=True)
def one(item):
 k,title=item
 q=meta.get(title,{})
 m=q.get('extmetadata',{})
 val=lambda k:clean(m.get(k,{}).get('value'))
 license=val('LicenseShortName');src=val('Credit'); url=q.get('url','').split('?')[0]
 r=dict(key=k,title=title,sourcePage='https://commons.wikimedia.org/wiki/File:'+urllib.parse.quote(title.replace(' ','_')),originalURL=url,license=license,licenseURL=val('LicenseUrl'),creatorCredit=val('Artist'),sourceCredit=src,date=val('DateTimeOriginal'),latitude=val('GPSLatitude'),longitude=val('GPSLongitude'),description=val('ImageDescription'),width=q.get('width'),height=q.get('height'))
 # All are independently checked Commons user-contributed stills. Fail closed if license metadata missing.
 if not (url.startswith('https://upload.wikimedia.org/') and (license.startswith('CC BY') or license=='CC0') and r['creatorCredit'] and 'own work' in src.lower()):
  r.update(status='rejected_missing_explicit_license_or_author');return r
 dst=SRC/(k+'.jpg')
 try:
  raw=dst.read_bytes() if dst.exists() else fetch(url,65)
  img=Image.open(io.BytesIO(raw));img.load()
  assert img.format=='JPEG' and img.size==(q['width'],q['height'])
  assert len(raw)==q['size']
  sha1=hashlib.sha1(raw).hexdigest()
  # MediaWiki SHA1 encoded base36; compare using arithmetic
  assert int(q['sha1'],36)==int(sha1,16) if len(q['sha1'])<40 else sha1==q['sha1']
  dst.write_bytes(raw)
  r.update(status='original validated',file='source-private/'+dst.name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 except Exception as e:r.update(status='download failed',error=str(e)[:300])
 return r
manifest=D/'manifest-public.json'
prev=json.loads(manifest.read_text()) if manifest.exists() else {'originals':[]}
existing={r['key']:r for r in prev.get('originals',[])}
records=[]
for item in first:
 k,t=item
 old=existing.get(k,{})
 if old.get('status')=='original validated' and (D/old['file']).exists() and hashlib.sha256((D/old['file']).read_bytes()).hexdigest()==old['sha256']:
  r=old
 else:
  # Rate-limit-respecting serial acquisition; stop on the first 429.
  time.sleep(12)
  r=one(item)
 records.append(r);print(r['key'],r['status'],r.get('error',''),flush=True)
 pending=[existing[q] for q in existing if q not in {x['key'] for x in records}]
 manifest.write_text(json.dumps({'originals':records+pending,'limits':'Licensed stills; no source pixels in GitHub. Image exact view and camera geometry to be independently assessed. Reuse preserves CC attribution and applicable share-alike.'},ensure_ascii=False,indent=2))
 if '429' in r.get('error',''):print('Rate limited; stop and resume only after cooldown',flush=True);break
records+= [x for x in existing.values() if x['key'] not in {r['key'] for r in records}]
good=[r for r in records if r['status']=='original validated']
for n in range(0,len(good),12):
 page=good[n:n+12];out=Image.new('RGB',(1440,4*290),'#eeeeee');d=ImageDraw.Draw(out)
 for j,r in enumerate(page):
  im=Image.open(D/r['file']);im.thumbnail((470,250));x=j%3*480;y=j//3*290
  out.paste(im,(x+(480-im.width)//2,y+30));d.text((x+5,y+5),r['key']+' '+r['date'][:10],fill='black')
 out.save(D/f'contact-{n//12+1}-private.jpg',quality=92)
print('verified',len(good),'of',len(records),flush=True)
