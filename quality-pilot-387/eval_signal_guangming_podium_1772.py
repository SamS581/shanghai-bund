"""Actual independent crop comparison, using predeclared fixed geometry-relative masks."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-guangming-1768';O=J/'signal-guangming-podium-render-1772';d=json.load(open(O/'podium-render-public.json'));crop=d['cropXYXY']
out={'limits':'Two wholly withheld crops; mask fixed before rendering; no moving person cleanup. Full crop and broad as well as raw fixed-region error, not a proof of lifelike realism.','rows':[]}
im=Image.new('RGB',(4*420,2*416));draw=ImageDraw.Draw(im)
for k,i in enumerate(d['localReserves']):
 ref=Image.open(D/f'source{i}-guangming-private.jpg').convert('RGB').crop(tuple(crop));rgb=np.asarray(ref,float)/255;mask=Image.new('L',ref.size);ImageDraw.Draw(mask).polygon([tuple(np.array(q)-crop[:2])for q in d['reservePolygons'][str(i)]],fill=1);mask=np.asarray(mask)>0
 row={'reserve':i,'pixels':int(mask.sum()),'variants':{}}
 for j,label in enumerate(['reference','baseline','physical','atlas']):
  pic=ref if j==0 else Image.open(O/f'{i}-{label}.png').convert('RGB');draw.text((j*420+4,k*416+4),f'{i} {label}',fill='white');im.paste(pic,(j*420,k*416+22))
  if j:
   q=np.asarray(pic,float)/255;e=np.abs(q-rgb);b=np.abs(gaussian_filter(q,(2,2,0))-gaussian_filter(rgb,(2,2,0)));row['variants'][label]={'wholeRawMAE':float(e.mean()),'fixedRawMAE':float(e[mask].mean()),'fixedBroadMAE':float(b[mask].mean())}
 out['rows'].append(row)
(O/'podium-evaluation-public.json').write_text(json.dumps(out,indent=2));im.save(O/'podium-comparison-private.jpg',quality=93);print(json.dumps(out,indent=2))
