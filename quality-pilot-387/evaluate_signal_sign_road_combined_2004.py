"""Recheck the two frozen local reserve source regions after integrating
independent candidates. Same camera, same source image and masks."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');src=cv2.resize(cv2.imread(str(R/'northern-lawn-landward-reserve53-private.jpg'))[...,::-1],(750,562),interpolation=cv2.INTER_AREA).astype(np.float32)/255
masks={name:cv2.imread(str(R/f),0)>0 for name,f in [('sign','northern-sign53-fixed-mask-private.png'),('road','northern-road-reserve53-fixed-mask-private.png')]}
rep={'limits':'Same local reserve53, frozen masks; source road region tiny and contains potential traffic occlusion, sign lower obscured support excluded. No global holdout claim.','pixels':{k:int(m.sum())for k,m in masks.items()}}
for v in ('sign-prior','sign-grounded','road-markings','sign-road-combined'):
 f=R/f'northern-lawn-landward-reserve53-{v}-render-private.png'
 if not f.exists():continue
 a=cv2.imread(str(f));assert a is not None;a=a[...,::-1].astype(np.float32)/255
 rep[v]={k+'RegionRGBError':float(abs(a[m]-src[m]).mean())for k,m in masks.items()};rep[v]['wholeFrameRGBError']=float(abs(a-src).mean())
print(json.dumps(rep,indent=2));(R/'northern-sign-road-combined-evaluation-public.json').write_text(json.dumps(rep,indent=2))
