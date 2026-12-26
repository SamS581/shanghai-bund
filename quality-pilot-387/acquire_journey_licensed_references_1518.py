"""Download exact openly licensed Wikimedia Commons originals for
elevated scene and real Pudong approach reference. Preserve author,
license and original link; never embed unlicensed or NC-restricted assets.
EXIF camera GPS/pose not assumed accurate, dates may predate target scene."""
import urllib.request as U,urllib.parse as Q,json,hashlib,re,concurrent.futures as cf
from pathlib import Path
from PIL import Image,ExifTags
D=Path('quality-pilot-387/journey-expansion-1493/licensed-reference-1518');D.mkdir(parents=True,exist_ok=True)
titles={
'pearl_glass_2023':'东方明珠玻璃栈道.jpg','pearl_northwest_2023':'东方明珠西北方向天际线.jpg','pearl_museum_2023':'浦东美术馆.jpg','pearl_ring_aerial_2023':'明珠环.jpg',
'shanghai_to_pearl_2017':'20170130从上海中心大厦观景台俯瞰东方明珠电视塔.jpg',
'pearl_night_2024a':'Oriental Pearl Tower, 30 June 2024.jpg','pearl_night_2024b':'Oriental Pearl Tower, 29 June 2024.jpg',
'pearl_ring_2025':'Lujiazui Roundabout and Oriental Pearl Tower 20251126.jpg',
'pudong_walk_2016':'Pudong-walkway-01.jpg','pearl_ring_east_2023':'Lujiazui Roundabout eastward view 20231209153318.jpg',
'dongchang_old_terminal_2018':'Dongchang Road Pier Building.jpg','dongchang_tunnel_2025':'Renmin Road Tunnel, Pudong portal (20251029082548).jpg',
'tower_night_2026a':'Shanghai Tower at night 20260417 (1).jpg','tower_night_2026b':'Shanghai Tower at night 20260417 (3).jpg',
'tower_dusk_2026':'Shanghai Tower at dusk 20260418.jpg','tower_ring_night_2026':'Shanghai Tower at night 20260418.jpg',
'ifc_tower_night_2026a':'Shanghai IFC with Shanghai Tower at background 20260418 (1).jpg',
'ifc_tower_night_2026b':'Shanghai IFC with Shanghai Tower at background 20260418 (2).jpg',
'ifc_tower_night_2026c':'Shanghai IFC with Shanghai Tower at background 20260418 (3).jpg',
'bank_china_night_2026':'Bank of China Tower Shanghai at night 20260418.jpg'}
headers={'User-Agent':'Shanghai-Reconstruction/1.0 (Commons license metadata research)'}
def get(url,timeout=100):
 return U.urlopen(U.Request(url,headers=headers),timeout=timeout).read()
raw=json.loads(get('https://commons.wikimedia.org/w/api.php?'+Q.urlencode({'action':'query','format':'json','prop':'imageinfo','iiprop':'url|size|extmetadata|sha1|mime','titles':'|'.join('File:'+x for x in titles.values())})))
pages={p['title'].replace('_',' '):p for p in raw['query']['pages'].values()}
def clean(v):return re.sub(r'<[^>]*>','',str(v)).strip()
def take(item):
 k,title=item;page=pages.get('File:'+title.replace('_',' '),{});ii=page.get('imageinfo',[{}])[0];m=ii.get('extmetadata',{})
 def val(t):return clean(m.get(t,{}).get('value',''))
 license=val('LicenseShortName');licurl=val('LicenseUrl');author=val('Artist')
 if license not in ['CC BY 4.0','CC BY-SA 4.0','CC BY-SA 3.0','CC BY-SA 2.5','CC0','Public domain']:return {'key':k,'title':title,'rejected':'unsupported or missing '+license}
 try:
  b=get(ii['url']);assert len(b)==ii['size'],(len(b),ii['size']);assert hashlib.sha1(b).hexdigest()==ii['sha1']
  f=D/(k+'.jpg');f.write_bytes(b);im=Image.open(f);assert im.size==(ii['width'],ii['height']);im.verify()
  q={'key':k,'title':title,'page':ii['descriptionurl'],'sourceURL':ii['url'],'author':author,'license':license,'licenseURL':licurl,'date':val('DateTimeOriginal'),'width':ii['width'],'height':ii['height'],'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'sha1':ii['sha1'],'sourceDescription':val('ImageDescription'),'note':'Reference only pending calibrated use; do not assume precise acquisition pose or same date as 2026 Mapillary.'}
  (D/(k+'-license.json')).write_text(json.dumps(q,ensure_ascii=False,indent=2));return q
 except Exception as e:return {'key':k,'title':title,'error':str(e)}
with cf.ThreadPoolExecutor(max_workers=4)as ex:
 rows=[]
 for item in ex.map(take,titles.items()):
  rows.append(item);print(item['key'],item.get('license',item.get('error',item.get('rejected'))),item.get('width'),item.get('height'),flush=True)
rep={'accepted':[q for q in rows if q.get('sha256')],'rejected':[q for q in rows if not q.get('sha256')],'limits':'Source acquisition only. No measured camera fit, no generated image; derivative licensing required when distributed.'}
(D/'licensed-reference-1518-public.json').write_text(json.dumps(rep,ensure_ascii=False,indent=2))
print(len(rep['accepted']),'verified images',sum(q['bytes']for q in rep['accepted']),flush=True)
