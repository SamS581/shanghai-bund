"""Prepare owner-authorized HEIC imagery for local photogrammetry.
Originals stay outside the repository; resized registered images and metadata
are private work products. Use lens, equivalent focal length, aspect and
orientation groups; never assume iPhone zoom variants share intrinsics.
"""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from PIL import Image,ImageOps,ImageDraw,ExifTags
import pillow_heif
p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
pillow_heif.register_heif_opener();a.output.mkdir(parents=True,exist_ok=True);(a.output/'images').mkdir(exist_ok=True);(a.output/'thumbs').mkdir(exist_ok=True)
def ll(g,k,sign):
 v=g.get(k)
 if not v:return None
 d,m,s=map(float,v);return sign*(d+m/60+s/3600)
def process(f):
 im=Image.open(f);d=im.getexif();e=d.get_ifd(ExifTags.IFD.Exif);g=d.get_ifd(ExifTags.IFD.GPSInfo)
 orig=im.size;equiv=float(e[41989]) if e.get(41989) else None;focal=float(e[37386]) if e.get(37386) else None
 img=ImageOps.exif_transpose(im).convert('RGB');w,h=img.size
 lat=ll(g,2,-1 if g.get(1)=='S' else 1);lon=ll(g,4,-1 if g.get(3)=='W' else 1)
 orientation='landscape' if w>=h else 'portrait'; group=f'lens{focal:.3f}_eq{equiv:.0f}_{orientation}' if focal and equiv else f'unknown_{f.stem}'
 out=a.output/'images'/group;out.mkdir(exist_ok=True)
 img.thumbnail((1600,1600),Image.Resampling.LANCZOS)
 # Keep an EXIF subset required for intrinsics; private original GPS and other
 # fields are kept in the local JSON, not in published visual assets.
 exif=Image.Exif();exif[271]='Apple';exif[272]=d.get(272,'iPhone');exif[34665]={37386:e.get(37386),41989:e.get(41989),42036:e.get(42036)} if e.get(37386) and e.get(41989) else {}
 img.save(out/(f.stem+'.jpg'),quality=94,exif=exif)
 img.thumbnail((220,150),Image.Resampling.LANCZOS);img.save(a.output/'thumbs'/(f.stem+'.jpg'),quality=85)
 return dict(name=f.name,relativeImage=f'{group}/{f.stem}.jpg',originalSize=orig,orientedSize=(w,h),lens=e.get(42036),focalMM=focal,equivalent35MM=equiv,orientation=orientation,localCaptureTime=e.get(36867),gpsLat=lat,gpsLon=lon,gpsAltitude=float(g[6]) if 6 in g else None,gpsDirection=float(g[17]) if 17 in g else None,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
with ProcessPoolExecutor(max_workers=4) as pool:
 rows=list(pool.map(process,sorted(a.input.glob('*.HEIC'))))
(a.output/'private-metadata.json').write_text(json.dumps(rows,indent=2)+'\n')
for start in range(0,len(rows),30):
 batch=rows[start:start+30];cols=6;sheet=Image.new('RGB',(cols*230,((len(batch)+cols-1)//cols)*180),'#111c29');d=ImageDraw.Draw(sheet)
 for j,r in enumerate(batch):
  x=j%cols*230+5;y=j//cols*180+5;im=Image.open(a.output/'thumbs'/(Path(r['name']).stem+'.jpg'));sheet.paste(im,(x,y));d.text((x,y+150),f"{r['name']} · {r['equivalent35MM']} mm",fill='white')
 sheet.save(a.output/f'contact-{start//30}.jpg',quality=89)
print('images',len(rows),'GPS',sum(r['gpsLat'] is not None and r['gpsLon'] is not None for r in rows),'direction',sum(r['gpsDirection'] is not None for r in rows),'group counts',Counter(Path(r['relativeImage']).parent.name for r in rows))
