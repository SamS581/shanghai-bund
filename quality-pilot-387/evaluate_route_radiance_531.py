"""Independent actual rendered source-bracket A/B and fixed water patch metrics.
No withheld photo appears in source preparation or render input."""
import numpy as np,json
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');d=p/'skyline-route-527-actual';refs=p/'skyline-holdouts-506';base=p/'skyline-actual-506';rows=[]
Y,X=np.mgrid[:640,:640];# fixed unobstructed region excluding obvious foreground poles
boxes={'-40.70-holdout':(210,410,620,490),'29.97-holdout':(220,410,610,490),'69.38-holdout':(210,410,620,490),'92.93-holdout':(210,410,620,490),'142.73-holdout':(210,410,620,490),'229.18-holdout':(55,415,600,520)}
def arr(f):return np.array(Image.open(f).convert('RGB'),dtype='f4')/255
for q in json.load(open(refs/'cases-private.json')):
 k=q['label'];B=base/(k+'-base.png')
 if not B.exists():continue
 A=arr(refs/(k+'.png'));mask=np.array(Image.open(refs/(k+'-mask.png')))>0;b=np.array(Image.open(refs/(k+'-skyline-band.png')))>0;x0,y0,x1,y1=boxes[k];water=(X>=x0)&(X<x1)&(Y>=y0)&(Y<y1);r={'case':k,'fixedBuildingPixels':int(mask.sum()),'fixedWaterRectanglePixels':int(water.sum())}
 for v in ('base','route-four','route-four-water','route-smooth-virtual-water'):
  f=B if v=='base' else d/(k+'-'+v+'.png')
  if not f.exists():continue
  a=arr(f);err=abs(A-a);r[v]={'buildingMAE':float(err[mask].mean()),'skylineBandMAE':float(err[b].mean()),'waterRectangleMAE':float(err[water].mean())}
 rows.append(r)
rep={'views':rows,'limits':'Water rectangle can contain dynamic vessel/people occlusion. Distant local appearance proxy is limited to captured path and lighting. Independent whole-photo test; visual quality and eye-level translation must also be checked.'}
(d/'evaluation.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
