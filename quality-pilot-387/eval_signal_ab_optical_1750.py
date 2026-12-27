from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
O=Path('quality-pilot-387/journey-expansion-1493/signal-ab-optical-1750');rep={'limits':'Paired identical walking cameras. Fixed rectangle includes visitors and stone, not a registered photograph. Relative display luma, not absolute photometry.','rows':[]}
o=Image.new('RGB',(1400,990));d=ImageDraw.Draw(o)
for i,n in enumerate(['nearA','nearB']):
 row={'view':n,'variants':{}}
 for j,l in enumerate(['prior','optical']):
  p=O/f'{n}-{l}.png';a=Image.open(p).convert('RGB');z=np.asarray(a,dtype=float)[350:590,200:800,:]/255;lin=np.where(z<=.04045,z/12.92,((z+.055)/1.055)**2.4);v=z@np.array([.2126,.7152,.0722]);g=lin@np.array([.2126,.7152,.0722]);row['variants'][l]={'encodedMeanLuma':float(v.mean()),'linearizedP10P50P90':np.quantile(g,[.1,.5,.9]).tolist(),'overexposedFraction':float((v>.95).mean())}
  o.paste(a.resize((700,467)),(j*700,i*495+28));d.text((j*700+15,i*495+8),f'{n}: {l}',fill='white')
 rep['rows'].append(row)
(O/'ab-optical-eval-public.json').write_text(json.dumps(rep,indent=2));o.save(O/'ab-optical-comparison-private.jpg',quality=94);print(json.dumps(rep,indent=2))
