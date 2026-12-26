from urllib.request import urlopen,Request
from urllib.parse import urlencode
from pathlib import Path
from PIL import Image,ImageOps
import hashlib,json,html,re,time
D=Path(__file__).resolve().parent;R=D/'reference-private';R.mkdir(exist_ok=True)
files={f'File:Shanghai Tower view 2016 {i}.jpg':f'fredlyfish-{i}' for i in [1,3,4,5,6,7,9]}
files.update({'File:View from Shanghai Tower Observation Deck.jpg':'cotopaxi-nw','File:View on the observatory level of Shanghai Tower.jpg':'gg001213-south'})
u='https://commons.wikimedia.org/w/api.php?'+urlencode({'action':'query','prop':'imageinfo','iiprop':'url|size|extmetadata|sha1|metadata','titles':'|'.join(files),'format':'json'})
def request(url):
 return urlopen(Request(url,headers={'User-Agent':'Shanghai3DResearch/1.0 (personal reconstruction references)'}),timeout=90).read()
d=json.loads(request(u));rec=[]
for p in d['query']['pages'].values():
 title=p['title']; key=files.get(title)
 if key is None:continue
 a=p['imageinfo'][0];x=a['extmetadata'];g=lambda k:html.unescape(re.sub('<[^>]*>','',x.get(k,{}).get('value','')))
 license=g('LicenseShortName');url=a['url']; file=R/(key+'.jpg')
 e={'key':key,'title':title,'author':g('Artist'),'date':g('DateTimeOriginal') or g('DateTime'),'license':license,'licenseURL':g('LicenseUrl'),'sourceURL':url,'sourcePage':a['descriptionurl'],'width':a['width'],'height':a['height'],'sha1':a['sha1'],'status':'metadata only','note':'historical reference not a survey; no whole-scene projection or raw media public commit'}
 if 'CC BY-SA 4.0' not in license and 'CC0' not in license:
  e['status']='license not selected';rec.append(e);continue
 try:
  if not file.exists():file.write_bytes(request(url))
  b=file.read_bytes(); im=Image.open(file);im.load()
  assert hashlib.sha1(b).hexdigest()==a['sha1'] and ImageOps.exif_transpose(im).size==(a['width'],a['height'])
  ex=im.getexif(); gps=ex.get_ifd(34853); e['exifGPS']={str(k):str(v) for k,v in gps.items()}; e['sha256']=hashlib.sha256(b).hexdigest();e['bytes']=len(b);e['status']='original verified'
  e['focalLengthEXIF']=str(ex.get(37386));e['focalLength35mmEXIF']=str(ex.get(41989));e['exifOrientation']=str(ex.get(274))
  thumb=ImageOps.exif_transpose(im);thumb.thumbnail((800,800));thumb.convert('RGB').save(R/(key+'-preview.jpg'),quality=85)
 except Exception as ex:
  e['error']=str(ex);print(key,e['error'],flush=True)
 rec.append(e);(D/'high-elevation-reference-public.json').write_text(json.dumps(rec,indent=2)); print(key,e['status'],e.get('exifGPS'),flush=True)
 time.sleep(.6)
