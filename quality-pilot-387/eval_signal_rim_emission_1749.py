"""Report broad fixed foreground encoded and linearized luminance; not a registered photograph test or photometric calibration."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';P=J/'signal-longitudinal-lamp-render-1743';D=J/'signal-downward-lamps-1747';H=J/'signal-rim-emission-trial-1748';O=J/'signal-rim-emission-selected-trial-1749';rep={'limits':'Paired identical calibrated model cameras, with original and two added fixture approaches. Fixed foreground rectangle is not a segmentation mask; includes rail and visitors. Not a registered reference-photo comparison. Linearized values are only display relative.','walks':[]}
o=Image.new('RGB',(2250,660));draw=ImageDraw.Draw(o)
for i in [1,2]:
 row={'walk':i,'variants':{}}
 for j,(p,lab) in enumerate([(P/f'night-walk-{i}-baseline.png','original'),(P/f'night-walk-{i}-candidate.png','inside shade'),(D/f'walk-{i}-candidate.png','below rim'),(H/f'walk-{i}-candidate.png','920 area (rejected)'),(O/f'walk-{i}-candidate.png','180 area')]):
  im=Image.open(p).convert('RGB');z=np.asarray(im,dtype=float)[360:590,200:800,:]/255;lin=np.where(z<=.04045,z/12.92,((z+.055)/1.055)**2.4);d=z@np.array([.2126,.7152,.0722]);l=lin@np.array([.2126,.7152,.0722])
  row['variants'][lab]={'encodedMeanLuma':float(d.mean()),'encodedMedianLuma':float(np.median(d)),'linearizedMeanLuma':float(l.mean()),'linearizedP10P50P90':np.quantile(l,[.1,.5,.9]).tolist(),'overexposedFraction':float((d>.95).mean())}
  o.paste(im.resize((450,300)),(450*j,330*(i-1)+30));draw.text((450*j+12,330*(i-1)+10),f'Walk {i}: {lab}',fill='white')
 rep['walks'].append(row)
(O/'photo-appearance-metrics-public.json').write_text(json.dumps(rep,indent=2));o.save(O/'night-lamp-comparison-private.jpg',quality=95)
print(json.dumps(rep,indent=2))
