from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-south-parapet-views-1769';B=J/'signal-connected-parapet-render-1792';O=J/'signal-middle-plinth-render-1803';crop=(0,490,1100,830);out={'limits':'Fixed local fixture rectangles independently visible in withheld source crops: 79 and 80. The mast and plinth do not have fully surveyed dimensions. No source reserve colors used.','rows':[]};im=Image.new('RGB',(1650,390));d=ImageDraw.Draw(im)
for k,(i,roi) in enumerate([(79,[175,0,375,250]),(80,[325,0,525,265])]):
 if not (O/f'{i}-candidate.png').exists():continue
 ref=Image.open(A/f'source{i}-parapet-private.jpg').convert('RGB').crop(crop);p0=Image.open(B/f'{i}-candidate.png').convert('RGB');p1=Image.open(O/f'{i}-candidate.png').convert('RGB');v=np.asarray(ref,float)/255;x0,y0,x1,y1=roi;row={'reserve':i,'roiXYXY':roi,'variants':{}}
 for j,(lab,p) in enumerate([('source',ref),('continuous wall',p0),('with plinth',p1)]):
  im.paste(p.resize((550,170)),(j*550,k*195+21));d.text((j*550+3,k*195+3),f'{i} {lab}',fill='white')
  if j:
   a=np.asarray(p,float)/255;b=np.abs(gaussian_filter(a,(2,2,0))-gaussian_filter(v,(2,2,0)));row['variants'][lab]={'wholeRawMAE':float(np.abs(a-v).mean()),'fixtureBroadMAE':float(b[y0:y1,x0:x1].mean())}
 out['rows'].append(row)
(O/'middle-plinth-evaluation-public.json').write_text(json.dumps(out,indent=2));im.save(O/'middle-plinth-comparison-private.jpg',quality=93);print(json.dumps(out,indent=2))
