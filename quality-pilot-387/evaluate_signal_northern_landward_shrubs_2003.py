"""Independent direct source evaluation of actual raised bed and shrub row
candidate vs selected CP995, with fixed lawn/architecture masks and a new
source-only low green hedge mask. No exact plant identity/leaf claim."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');views={}
for i in (52,53):
 src=cv2.resize(cv2.imread(str(R/f'northern-lawn-landward-reserve{i}-private.jpg'))[...,::-1],(750,562),interpolation=cv2.INTER_AREA).astype(np.float32)/255;r,g,b=src.transpose(2,0,1);l=src@np.array([.2126,.7152,.0722]);h,w=l.shape;y,x=np.indices(l.shape)
 shrub=(y>=h*.425)&(y<=h*.535)&(g>r*.90)&(g>b*1.16)&(l<.18)&(l>.009)&(g-b>.018);shrub=cv2.morphologyEx(shrub.astype('uint8'),cv2.MORPH_CLOSE,np.ones((4,4),np.uint8));shrub=cv2.morphologyEx(shrub,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
 masks={'lowHedge':shrub,'grass':cv2.imread(str(R/f'northern-landward-reserve{i}-grass-fixed-mask-private.png'),0)>0,'neutralArchitecture':cv2.imread(str(R/f'northern-landward-reserve{i}-neutralArchitecture-fixed-mask-private.png'),0)>0,'upperStaticCrop':cv2.imread(str(R/f'northern-landward-reserve{i}-upperStaticCrop-fixed-mask-private.png'),0)>0}
 cv2.imwrite(str(R/f'northern-landward-reserve{i}-lowHedge-fixed-mask-private.png'),shrub.astype('uint8')*255);rep={'eligiblePixels':{k:int(v.sum())for k,v in masks.items()}}
 for variant in ('candidate','shrubs'):
  f=R/f'northern-lawn-landward-reserve{i}-{variant}-render-private.png'
  if not f.exists():continue
  a=cv2.imread(str(f))[...,::-1].astype(np.float32)/255;assert a.shape==src.shape;rep[variant]={k:float(np.abs(a[m]-src[m]).mean())for k,m in masks.items()}
 if 'shrubs'in rep:rep['errorReductionPercent']={k:100*(1-rep['shrubs'][k]/rep['candidate'][k])for k in masks}
 views[str(i)]=rep;print(i,rep)
(R/'northern-landward-shrubs-reserve-public.json').write_text(json.dumps({'limits':'Two independent direct landward source views, existing static masks and predeclared low green hedge color region. Physical model vs source, not individual leaves or full scene.', 'views':views},indent=2))
