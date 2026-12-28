"""Freeze independent source grass and neutral architecture masks without
using rendered candidate. Evaluate actual calibrated renders for these
localized regions, not moving people or overall lifelike status."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');views={}
for i in (52,53):
 src=cv2.resize(cv2.imread(str(R/f'northern-lawn-landward-reserve{i}-private.jpg'))[...,::-1],(750,562),interpolation=cv2.INTER_AREA).astype(np.float32)/255
 r,g,b=src.transpose(2,0,1);l=src@np.array([.2126,.7152,.0722]);h,w=l.shape;y,x=np.indices(l.shape)
 grass=(y>h*.42)&(y<h*.70)&(g>r*1.11)&(g>b*1.36)&(g-b>.09)&(l>.135)&(l<.72)
 grass=cv2.morphologyEx(grass.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
 arch=(y>h*.13)&(y<h*.49)&(l>.28)&((np.max(src,axis=2)-np.min(src,axis=2))<.15)
 static=(y<h*.61)&(y>h*.09)
 masks={'grass':grass,'neutralArchitecture':arch,'upperStaticCrop':static}
 for key,m in masks.items():cv2.imwrite(str(R/f'northern-landward-reserve{i}-{key}-fixed-mask-private.png'),m.astype('uint8')*255)
 rep={'eligiblePixels':{k:int(v.sum())for k,v in masks.items()}}
 for variant in ('prior','candidate'):
  f=R/f'northern-lawn-landward-reserve{i}-{variant}-render-private.png'
  if not f.exists():continue
  a=cv2.imread(str(f))[...,::-1].astype(np.float32)/255;assert a.shape==src.shape
  rep[variant]={k:float(np.abs(a[m]-src[m]).mean())for k,m in masks.items()}
 if 'candidate'in rep:rep['errorReductionPercent']={k:100*(1-rep['candidate'][k]/rep['prior'][k])for k in masks}
 views[str(i)]=rep;print(i,rep)
(R/'northern-landward-refinement-reserve-public.json').write_text(json.dumps({'limits':'Independent direct landward source cuts from same wholly withheld panoramas; predeclared grass/neutral static region masks, exclude lower moving-person area for upper crop. No claim of global lifelike quality.', 'views':views},indent=2))
