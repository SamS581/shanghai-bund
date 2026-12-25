from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'night-west-783';q=json.load(open(d/'context-788-private.json'));A=np.load(d/'context-788-private.npz');rng=np.random.default_rng(788);pal=rng.integers(40,245,(len(q['objects']),3),dtype='u1')
def vis(A,ref,path):
 img=np.zeros((*A.shape,3),'u1');ok=A>=0;img[ok]=pal[A[ok]];photo=np.asarray(Image.open(ref).convert('RGB').resize(A.shape[::-1]));out=np.uint8(photo*.64+img*.36);out[~ok]=photo[~ok];o=Image.fromarray(out);dr=ImageDraw.Draw(o)
 for i in np.unique(A[ok]):
  yy,xx=np.where(A==i)
  if len(xx)<100:continue
  dr.text((float(np.median(xx)),float(np.median(yy))),str(i),fill='white',stroke_width=1,stroke_fill='black')
 o.save(path,quality=90)
vis(A['sourceIDs'],d/'lloyd-tudor-2024.jpg',d/'source-city-label-788-private.jpg');vis(A['eyeIDs'],p/'central-integrated-774-actual/eye-45-west-night-oidn.png',d/'eye-city-label-788-private.jpg')
