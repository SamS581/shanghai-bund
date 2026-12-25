"""Inspect public CC BY 4.0 HSRD-100 scan-render previews for seated
postures. Do not download source person photographs, identity metadata
or infer demographic properties. Keep preview contact sheets private."""
import json,subprocess,concurrent.futures
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/assets/hsrd-767');p.mkdir(exist_ok=True);q=p/'preview';q.mkdir(exist_ok=True)
rows=json.load(open('/tmp/hsrd-preview-tree.json'));files=[r['path'] for r in rows if r['path'].endswith('-Cover.jpg')];base='https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main/'
def get(f):
 dst=q/Path(f).name
 if dst.exists():return dst
 try:
  subprocess.run(['curl','-fsSL','--max-time','60',base+f,'-o',str(dst)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  im=Image.open(dst);im.thumbnail((800,320));im.convert('RGB').save(dst,quality=88);return dst
 except (Exception,):return None
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as e:results=[x for x in e.map(get,files) if x]
print('previews',len(results),flush=True)
# display individual cover previews at 3x8 per sheet, high enough to
# select full-body seated posture without identifying any person.
for k in range(0,len(results),24):
 out=Image.new('RGB',(1200,8*150),(36,36,36));d=ImageDraw.Draw(out)
 for j,f in enumerate(results[k:k+24]):
  x=(j%3)*400;y=(j//3)*150;im=Image.open(f).convert('RGB');im.thumbnail((390,125));out.paste(im,(x+(400-im.width)//2,y));d.text((x+6,y+125),f.stem.replace('-Cover',''),fill='white')
 out.save(p/f'posture-sheet-{k//24:02d}-private.jpg',quality=91)
