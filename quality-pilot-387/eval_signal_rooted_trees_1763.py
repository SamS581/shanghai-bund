from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');C=J/'signal-south-roadside-wide-1762';A=J/'signal-south-roadside-canopy-1762';O=J/'signal-south-rooted-render-1763';d=json.load(open(O/'rooted-render-public.json'));crop=d['cropXYXY'];res={'limits':'Independent local native photo crop, pre-existing green foliage semantic mask (not a precise individual tree annotation); no source withholding violation. Candidate appearance and physical scene inspection both needed.','rows':[]}
im=Image.new('RGB',(990,910));dr=ImageDraw.Draw(im)
for k,i in enumerate(d['localReserves']):
 refim=Image.open(C/f'source{i}-foliage-private.jpg').convert('RGB').crop(tuple(crop));ref=np.asarray(refim,float)/255;mask=np.asarray(Image.open(A/f'mask-{i}-private.png').crop(tuple(crop)))>0;row={'reserve':i,'maskPixels':int(mask.sum()),'variants':{}}
 for j,(lab,b) in enumerate([('real withheld photo',refim),('prior scene',Image.open(O/f'{i}-baseline.png').convert('RGB')),('rooted trees',Image.open(O/f'{i}-candidate.png').convert('RGB'))]):
  im.paste(b,(j*330,k*455+23));dr.text((j*330+4,k*455+4),f'{i} {lab}',fill='white')
  if j:
   q=np.asarray(b,float)/255;row['variants'][lab]={'maskRawMAE':float(np.abs(q-ref)[mask].mean()),'maskBroad2pxMAE':float(np.abs(gaussian_filter(q,(2,2,0))-gaussian_filter(ref,(2,2,0)))[mask].mean()),'wholeCropMAE':float(np.abs(q-ref).mean())}
 res['rows'].append(row)
(O/'rooted-evaluation-public.json').write_text(json.dumps(res,indent=2));im.save(O/'rooted-comparison-private.jpg',quality=91);print(json.dumps(res,indent=2))
