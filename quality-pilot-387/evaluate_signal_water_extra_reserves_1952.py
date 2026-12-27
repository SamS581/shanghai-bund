"""Raw source-only reserve water comparison, additionally trim to common pretrial visible
water support to avoid modeled rail. No candidate-dependent mask or training fit."""
import json,numpy as np
from PIL import Image
from pathlib import Path
O=Path('quality-pilot-387/journey-expansion-1493/signal-north-water-1951')
b={62:(642,328,818,430),45:(70,330,620,440)}
out={'limits':'Additional local reserve photos. Source rectangles fixed pretrial; upper rows common-water support selected before inspecting candidate because baseline rail intersects lower rows. Actual same-camera raw render; not a dynamic-reflection test. No prior whole-project holdout guarantee.','tests':[]}
for i,box in b.items():
 source=np.asarray(Image.open(O/f'water-reserve-{i}-private.png').crop(box).convert('RGB'),float)/255
 a=[source,*[np.asarray(Image.open(O/f'water-extra-{i}-{v}.png').convert('RGB'),float)/255 for v in ['prior','balanced']]]
 assert a[0].shape==a[1].shape==a[2].shape
 # Common visible water top rectangle. Both candidate/previous same geometry.
 end={62:60,45:80}[i];v=[x[:end] for x in a];ref=v[0];d={}
 for name,x in zip(['source','prior','balanced'],v):
  lum=x@np.array([.2126,.7152,.0722]);d[name]={'rgbMAE':float(abs(x-ref).mean()),'medianRGB':np.median(x,axis=(0,1)).tolist(),'lumaStd':float(np.std(lum)),'meanAbsoluteHorizontalLumaGradient':float(np.abs(np.diff(lum,axis=1)).mean()),'meanAbsoluteVerticalLumaGradient':float(np.abs(np.diff(lum,axis=0)).mean())}
 out['tests'].append({'row':i,'sourceCrop':box,'commonRows':end,'pixels':int(ref.shape[0]*ref.shape[1]),'results':d,'improvementPct':100*(d['prior']['rgbMAE']-d['balanced']['rgbMAE'])/d['prior']['rgbMAE']})
(O/'water-extra-evaluation-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
