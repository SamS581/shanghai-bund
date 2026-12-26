from urllib.request import urlopen,Request
from urllib.parse import urlencode
from pathlib import Path
from PIL import Image,ImageOps
import hashlib,json,html,re,time
D=Path(__file__).resolve().parent;R=D/'reference-private';R.mkdir(exist_ok=True)
files={'File:20191114 SWFC from Shanghai Tower-1.jpg':'swfc-2019-a','File:20191114 SWFC from Shanghai Tower-2.jpg':'swfc-2019-b','File:上海国际金融中心.jpg':'swfc-2017-gg','File:Shanghai World Financial Center from Shanghai Tower.png':'swfc-2017-seb','File:Shanghai World Financial Tower seen from Shanghai Tower.jpg':'swfc-2016-cot','File:Shanghai World Financial Center (Top).jpg':'swfc-2009-from-jin','File:JinMao Tower von oben.jpg':'jin-2008-from-swfc','File:Shanghai Skyline from Shanghai World Financial Center.jpg':'jin-2015-from-swfc','File:Shanghai Jin Mao Tower 5166298.jpg':'jin-2015-ground'}
u='https://commons.wikimedia.org/w/api.php?'+urlencode({'action':'query','prop':'imageinfo','iiprop':'url|size|extmetadata|sha1','titles':'|'.join(files),'format':'json'})
def get(u):return urlopen(Request(u,headers={'User-Agent':'Shanghai3DResearch/1.0 (personal reconstruction references)'}),timeout=60).read()
data=json.loads(get(u));rec=[]
for p in data['query']['pages'].values():
 title=p['title'];key=files.get(title)
 if not key: continue
 if 'imageinfo' not in p:continue
 a=p['imageinfo'][0];x=a['extmetadata'];g=lambda k:html.unescape(re.sub('<[^>]*>','',x.get(k,{}).get('value','')))
 license=g('LicenseShortName');url=a['url']; ext='.png' if title.lower().endswith('.png') else '.jpg';f=R/(key+ext)
 e={'key':key,'title':title,'author':g('Artist'),'date':g('DateTimeOriginal') or g('DateTime'),'license':license,'licenseURL':g('LicenseUrl'),'sourceURL':url,'sourcePage':a['descriptionurl'],'width':a['width'],'height':a['height'],'sha1':a['sha1'],'status':'metadata only','note':'Reference only. No raw image or derivative embedded; historical geometry evidence, not current survey.'}
 if not any(l in license for l in ('CC BY-SA','CC BY','CC0','Public domain')):
  rec.append(e);continue
 try:
  if not f.exists():f.write_bytes(get(url))
  b=f.read_bytes();im=Image.open(f);im.load()
  assert hashlib.sha1(b).hexdigest()==a['sha1']
  assert ImageOps.exif_transpose(im).size==(a['width'],a['height'])
  ex=im.getexif();gps=ex.get_ifd(34853);e['exifGPS']={str(k):str(v)for k,v in gps.items()};e['focalLengthEXIF']=str(ex.get(37386));e['focalLength35mmEXIF']=str(ex.get(41989));e['sha256']=hashlib.sha256(b).hexdigest();e['bytes']=len(b);e['file']=f.name;e['status']='original verified'
  im=ImageOps.exif_transpose(im);im.thumbnail((1200,1200));im.convert('RGB').save(R/(key+'-preview.jpg'),quality=90)
 except Exception as ex:e['error']=str(ex)
 rec.append(e);(D/'roof-license-public.json').write_text(json.dumps(rec,indent=2));print(key,e['status'],license,e.get('error'),flush=True)
 time.sleep(.5)
