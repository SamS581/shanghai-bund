"""Frozen whole-photo reserve masks, physical candidate compared to previous geometry."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-bund-soho-context-candidate';O=J/'signal-huarong-render-1757';d=json.load(open(O/'huarong-render-public.json'));crop=d['cropXYXY'];res={'limits':'Two actual global whole-photo reserve crops, manually predeclared static Huarong masks. No holdout fitting. The full walk has no independent aligned reference.','rows':[]};im=Image.new('RGB',(1260,660));dr=ImageDraw.Draw(im)
for i,(k,poly) in enumerate(d['globalStaticPolygons'].items()):
 refim=Image.open(A/f'global-reserve-{k}-private.jpg').convert('RGB').crop(tuple(crop));ref=np.asarray(refim,float)/255;mask=Image.new('L',refim.size);ImageDraw.Draw(mask).polygon([(x-crop[0],y-crop[1])for x,y in poly],fill=1);m=np.asarray(mask)>0;r={'reserve':k,'regionPolygon':poly,'pixels':int(m.sum()),'variants':{}}
 for j,(lab,b) in enumerate([('actual source',refim),('prior mapped rectangle',Image.open(O/f'{k}-baseline.png').convert('RGB')),('physical Huarong',Image.open(O/f'{k}-physical.png').convert('RGB'))]):
  im.paste(b.resize((420,300),Image.Resampling.NEAREST),(j*420,i*330+25));dr.text((j*420+8,i*330+6),f'{i+1} {lab}',fill='white')
  if j:
   a=np.asarray(b,float)/255;assert a.shape==ref.shape;r['variants'][lab]={'staticRawMAE':float(np.abs(a-ref)[m].mean()),'staticBroad2pxMAE':float(np.abs(gaussian_filter(a,(2,2,0))-gaussian_filter(ref,(2,2,0)))[m].mean()),'wholeCropMAE':float(np.abs(a-ref).mean())}
 res['rows'].append(r)
(O/'huarong-evaluation-public.json').write_text(json.dumps(res,indent=2));im.save(O/'huarong-comparison-private.jpg',quality=94);print(json.dumps(res,indent=2))
