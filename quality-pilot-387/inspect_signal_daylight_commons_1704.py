"""Fetch licensed Commons thumbnails for a geographically relevant 2024
photo series; retain attribution and inspect actual scene coverage."""
import urllib.request,json,time,re,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
O=Path('quality-pilot-387/journey-expansion-1493/signal-daylight-commons-1704')
rows=json.load(open(O/'commons-manifest-private.json'));manifest=[]
for q in rows:
 n=int(re.search(r'\((\d+)\)',q['title'])[1]);fn=O/f'commons-{n}-thumb.jpg'
 if q['license']!='CC BY-SA 4.0':continue
 try:
  if not fn.exists():
   u=q['thumburl'];req=urllib.request.Request(u,headers={'User-Agent':'Bund visual reconstruction educational project (Commons attribution maintained)'});data=urllib.request.urlopen(req,timeout=20).read();fn.write_bytes(data);time.sleep(.3)
  a=Image.open(fn);a.verify();manifest.append({'number':n,'title':q['title'],'author':q['author'],'license':q['license'],'originalURL':q['url'],'sourcePage':'https://commons.wikimedia.org/wiki/'+q['title'].replace(' ','_'),'sha256Thumb':hashlib.sha256(fn.read_bytes()).hexdigest(),'gps':q['gps']})
 except Exception as e:print(n,type(e).__name__,str(e)[:150],flush=True)
(O/'commons-screen-public.json').write_text(json.dumps(manifest,indent=2))
g=Image.new('RGB',(1000,((len(manifest)+4)//5)*140),'#202020');d=ImageDraw.Draw(g)
for k,q in enumerate(manifest):
 im=Image.open(O/f"commons-{q['number']}-thumb.jpg").convert('RGB');im.thumbnail((194,113));x=k%5*200;y=k//5*140;g.paste(im,(x+(194-im.width)//2,y+22));d.text((x+4,y+4),str(q['number']),fill='white')
g.save(O/'commons-contact-private.jpg',quality=86);print('verified',len(manifest),flush=True)
