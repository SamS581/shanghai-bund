"""Frozen globally reserved whole-photo upper tower crop comparisons, no fit."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-bund-soho-context-candidate';P=J/'signal-bund-soho-render-1738';O=J/'signal-soho-upper-wall-1753';plan=json.load(open(A/'comparison-camera-plan.json'))
out={'limits':'Frozen upper building crops from two global whole-photo appearance reserves never used in texture baking, RGB error not photometric calibration. No adjustment of holdout alignment.','rows':[]};im=Image.new('RGB',(1500,830));dr=ImageDraw.Draw(im)
for i,(k,q) in enumerate([(k,v)for k,v in plan.items()if isinstance(v,dict)and v.get('role')=='appearance-reserve']):
  refim=Image.open(A/f'global-reserve-{k}-private.jpg').convert('RGB').crop(tuple(q['upper_tower_suggested_crop_xyxy']));ref=np.asarray(refim,float)/255;r={'reserve':k,'cropXYXY':q['upper_tower_suggested_crop_xyxy'],'variants':{}}
  for j,(lab,b) in enumerate([('source',refim),('prior proxy',Image.open(P/f'{k}-baseline.png')),('initial replacement',Image.open(P/f'{k}-candidate.png')),('physical correction',Image.open(O/f'{k}-physical.png')),('fixed photo wall',Image.open(O/f'{k}-atlas.png'))]):
   b=b.convert('RGB');im.paste(b.resize((300,380),Image.Resampling.NEAREST),(j*300,i*415+30));dr.text((j*300+12,i*415+8),lab,fill='white')
   if j:
    arr=np.asarray(b,float)/255;assert arr.shape==ref.shape;(r['variants'])[lab]={'rawMAE':float(np.abs(arr-ref).mean()),'broad2pxMAE':float(np.abs(gaussian_filter(arr,(2,2,0))-gaussian_filter(ref,(2,2,0))).mean())}
  out['rows'].append(r)
(O/'upper-wall-evaluation-public.json').write_text(json.dumps(out,indent=2));im.save(O/'soho-upper-wall-comparison-private.jpg',quality=94);print(json.dumps(out,indent=2))
