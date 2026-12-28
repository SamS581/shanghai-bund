"""Reuse the frozen CP993 source lawn mask and prior actual render;
compare extension without adapting the evaluation region."""
from pathlib import Path
import numpy as np,cv2,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');report={}
for i in (52,53):
 name='northern-canopy-reserve-west52-private.jpg' if i==52 else 'nearby-night-neighbor-dusk-original-compass-ultrawide-0-private.jpg'
 src=cv2.resize(cv2.imread(str(R/name)),(1300,976),interpolation=cv2.INTER_AREA)[400:878,:559,::-1].astype(np.float32)/255
 mask=cv2.imread(str(R/f'northern-grass-reserve{i}-fixed-mask-private.png'),0)>0;rep={'eligiblePixels':int(mask.sum())}
 for k in ('prior','extension'):
  a=cv2.imread(str(R/f'northern-grass-reserve{i}-{k}-private.png'))[...,::-1].astype(np.float32)/255
  assert a.shape==src.shape
  rep[k]={'lawnMeanRGBError':float(np.abs(a[mask]-src[mask]).mean()),'lawnMedianRGB':np.median(a[mask],axis=0).tolist(),'wholeCropMeanRGBError':float(np.abs(a-src).mean())}
 rep['lawnErrorReductionPercent']=100*(1-rep['extension']['lawnMeanRGBError']/rep['prior']['lawnMeanRGBError']);report[str(i)]=rep
 print(i,rep)
(R/'northern-lawn-extension-reserve-public.json').write_text(json.dumps({'limits':'Independent wholly withheld two actual source camera renders; original fixed mask from grass candidate reused, not adapted to this trial. Static grass only; thin inferred raised platform not surveyed exact structure.', 'views':report},indent=2))
