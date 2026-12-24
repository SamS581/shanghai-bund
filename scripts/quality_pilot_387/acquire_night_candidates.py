import concurrent.futures,hashlib,json,subprocess,urllib.parse
from PIL import Image,ImageOps,ImageDraw
from pathlib import Path
out=Path('quality-pilot-387/assets/night');out.mkdir(exist_ok=True,parents=True)
sources=[('The_skyline_of_Pudong_at_night.jpg','Lloyd Tudor','CC BY-SA 4.0'),('Shanghai_skyline_at_night.jpg','Ernest Jourdier','CC BY 4.0'),('Pudong_skyline_at_night_from_Huangpu_River_20260417_(2).jpg','DvTor8303','CC0')]
def get(item):
 title,credit,lic=item;h=hashlib.md5(title.encode()).hexdigest();url='https://upload.wikimedia.org/wikipedia/commons/'+h[0]+'/'+h[:2]+'/'+urllib.parse.quote(title);p=out/title
 if not p.exists():subprocess.run(['curl','-L','--retry','1','--max-time','90','-A','ShanghaiBundReconstruction/1.0 licensed image research','-fsS',url,'-o',str(p)],check=True)
 im=ImageOps.exif_transpose(Image.open(p));im.load()
 return {'file':title,'url':url,'sourcePage':'https://commons.wikimedia.org/wiki/File:'+urllib.parse.quote(title),'author':credit,'license':lic,'size':list(im.size),'sha256':hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as p:rows=list(p.map(get,sources))
g=Image.new('RGB',(3*700,490),'white');d=ImageDraw.Draw(g)
for i,r in enumerate(rows):
 im=ImageOps.exif_transpose(Image.open(out/r['file']));im.thumbnail((700,460));g.paste(im,(i*700,30));d.text((i*700+6,6),f'{i} {r["author"]} {r["license"]}',fill='black')
g.save(out/'source-comparison.jpg',quality=95);(out/'manifest.json').write_text(json.dumps(rows,indent=2));print(rows)
