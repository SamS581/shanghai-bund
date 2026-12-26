import urllib.request,urllib.parse,json,hashlib,pathlib
from PIL import Image,ImageDraw
p=pathlib.Path('quality-pilot-387/floodwall-night-1196')
names=['File:The Bund at Night.png','File:Bund at night Shanghai.jpg','File:Shanghai Bund at night 20260417 (2).jpg']
def get(url,timeout):return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Bund-physical-reconstruction-research/1.0 (licensed media inspection)'}),timeout=timeout).read()
params={'action':'query','format':'json','formatversion':'2','prop':'imageinfo','iiprop':'url|size|sha1|extmetadata|metadata','titles':'|'.join(names)}
D=json.loads(get('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(params),40));rows=[]
for page in D['query']['pages']:
 if 'imageinfo' not in page:continue
 i=page['imageinfo'][0];em=i['extmetadata'];lic=em.get('LicenseShortName',{}).get('value','');u=i['url']
 if not any(x in lic for x in ('CC0','CC BY','Public domain')):print('skip license',page['title'],lic);continue
 key=names.index(page['title']) if page['title'] in names else len(rows)
 fn=p/f'context-{key:02d}.{urllib.parse.urlparse(u).path.rsplit(chr(46),1)[1]}'
 b=get(u,75);assert len(b)==i['size'] and hashlib.sha1(b).hexdigest()==i['sha1'],(page['title'],len(b),i['size']);fn.write_bytes(b)
 im=Image.open(fn);im.verify()
 row={'index':key,'title':page['title'],'file':fn.name,'source':i['descriptionurl'],'license':lic,'licenseURL':em.get('LicenseUrl',{}).get('value'),'author':['Maple Doctor','Ernest Jourdier','DvTor8303'][key],'width':i['width'],'height':i['height'],'sha1':i['sha1'],'bytes':i['size'],'purpose':'Training candidate for floodwall panel geometry, existing sources and modern west00/01/02 reserve not used for new material fit.'};rows.append(row);print(row,flush=True)
(p/'source-metadata-1196-private.json').write_text(json.dumps(D,indent=2));(p/'sources-1196-public.json').write_text(json.dumps(rows,indent=2))
grid=Image.new('RGB',(900,400*len(rows)),'#222');dr=ImageDraw.Draw(grid)
for j,q in enumerate(rows):
 im=Image.open(p/q['file']).convert('RGB');im.thumbnail((880,370));grid.paste(im,((900-im.width)//2,400*j+22));dr.text((5,400*j+3),q['title']+' | '+q['license'],fill='white')
grid.save(p/'source-grid-1196-private.jpg',quality=93)
