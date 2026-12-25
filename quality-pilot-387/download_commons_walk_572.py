from pathlib import Path
import urllib.request,hashlib,json,urllib.parse
from PIL import Image,ImageOps
p=Path('quality-pilot-387/commons-walk-572');p.mkdir(exist_ok=True);rows=[]
files=[(f'hsbc-walk-{i}',f'20191112 HSBC Building Bund walkway-{i}.jpg','Balon Greyjoy','2019-11-12','CC0 1.0','https://creativecommons.org/publicdomain/zero/1.0/') for i in range(1,5)]
files += [('night-promenade-2011','Bund Promenade at Night 夜の外灘の遊歩道 - panoramio.jpg','Bohao Zhao','2011-09-28','CC BY 3.0','https://creativecommons.org/licenses/by/3.0/'),('night-bund-2025','Bund at night Shanghai.jpg','Ernest Jourdier','2025-06-20','CC BY 4.0','https://creativecommons.org/licenses/by/4.0/'),('crowd-evening-2013','Crowded Bund on summer evening.jpg','Daniel Case','2013-08-03','CC BY-SA 3.0','https://creativecommons.org/licenses/by-sa/3.0/')]
for name,original,author,date,license,link in files:
 f=original.replace(' ','_');md=hashlib.md5(f.encode()).hexdigest();url=f'https://upload.wikimedia.org/wikipedia/commons/{md[0]}/{md[:2]}/{urllib.parse.quote(f)}';path=p/(name+'.jpg')
 try:
  if not path.exists():
   r=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'BundResearch/1.0 (Wikimedia public source research and licensed use)'}),timeout=45);path.write_bytes(r.read())
  im=Image.open(path);im.verify();im=Image.open(path);gps=im.getexif().get_ifd(34853);sha=hashlib.sha1(path.read_bytes()).hexdigest();row=dict(file=path.name,original=url,page='https://commons.wikimedia.org/wiki/File:'+urllib.parse.quote(f),author=author,date=date,license=license,licenseURL=link,pixels=im.size,sha1=sha,bytes=path.stat().st_size,role='candidate reference only; not embedded or registered',gpsRaw=str(gps));rows.append(row);print(row,flush=True)
 except Exception as e: print(name,str(e),flush=True)
(p/'source-attribution.json').write_text(json.dumps({'sources':rows,'limits':'Historical source dates differ. Night photos not radiometrically calibrated. Use visual evaluation and calibrated static geometry only; no person likeness or texture extraction without verified source license/need.'},indent=2))
