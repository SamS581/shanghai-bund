"""Compare actual angular/consensus radiance with fixed primary texture and prior.
Object masks use fixed fitted geometry rectangles as in previous evaluation,
not tuned on whole-photo reserves.
"""
import cv2,numpy as np,json
from dense_signal_east_planesweep_1958 import O,load,skyline_mask,cy
prior=json.load(open(O/'east-direct-landmark-evaluation-public.json'))['rows'];out=[]
for q in prior:
 i=q['row'];im,_=load(i);m=skyline_mask(im);m[int(cy-4):]=False;m=cv2.resize(m.astype('uint8'),(900,525),interpolation=cv2.INTER_NEAREST)[:423].astype(bool)
 ref=cv2.resize(cv2.imread(str(O/f'view{i:02d}-private.jpg')),(900,525),interpolation=cv2.INTER_AREA)[:423].astype(float)
 variants=[]
 for v in ['current','direct-landmarks','radiance-angular','radiance-consensus']:
  p=O/f'east{i}-{v}-private.png'
  if not p.exists():continue
  img=cv2.imread(str(p)); 
  if img is None:continue
  e=abs(img.astype(float)-ref).mean(2);d={'variant':v,'wholeSkyline':float(e[m].mean()),'wholeCrop':float(e.mean()),'landmarks':{}}
  for r in q['landmarks']:
   x0,y0,x1,y1=r['fixedRectangle'];d['landmarks'][r['landmark']]=float(e[y0:y1,x0:x1].mean())
  variants.append(d)
 out.append({'row':i,'variants':variants})
(O/'east-landmark-radiance-evaluation-public.json').write_text(json.dumps({'limits':'Actual Cycles fixed geometry and source-aligned angular native atlas; rectangles predeclared from training geometry. All prior reserves retained.','rows':out},indent=2))
for r in out:print(r['row'],[(q['variant'],round(q['wholeSkyline'],2),{k:round(v,2)for k,v in q['landmarks'].items()})for q in r['variants']])
