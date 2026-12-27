"""Evaluate fixed projected lower-shaft polygons in independently withheld views."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
cameras=json.load(open(R/'hotel-wall-reserve-camera-private.json'))
views=json.load(open(R/'hotel-connected-warp-render-public.json'))['views']
results=[]
for i in [64,85]:
 c=cameras[str(i)];C=np.array(c['centerMap']);A=np.array(c['frame']);K=np.array(c['K'])
 box=next(v['crop'] for v in views if v['wholePhotoReserve']==i)
 reference=Image.open(R/f'hotel-reserve{i}-raw-projected-private.png').convert('RGB').resize((900,600),Image.Resampling.LANCZOS).crop(box)
 w,h=reference.size;mask=Image.new('L',(w,h));d=ImageDraw.Draw(mask)
 for face in ['9-10','10-11','11-0']:
  v=np.load(R/f'hotel-lower-plane-{face}-private.npz')['vertices']
  q=(v-C)@A.T;p=(q@K.T);p=p[:,:2]/p[:,2:3]/2-np.array(box[:2]);d.polygon([tuple(x) for x in p],fill=255)
 src=np.asarray(reference,dtype=float)/255;roi=np.asarray(mask)>0
 neutral=roi & (src.mean(axis=2)>.16) & ((src[:,:,1]-src[:,:,0])<.035) & ((src[:,:,2]-src[:,:,0])<.08)
 record={'wholePhotoReserve':i,'wholeCropPixels':w*h,'lowerProjectedPixels':int(roi.sum()),'sourceNeutralPixels':int(neutral.sum()),'results':{}}
 for v in ['prior','observed','combined']:
  im=Image.open(R/f'hotel-dusk-native-reserve{i}-{v}-private.png').convert('RGB').resize((w,h),Image.Resampling.LANCZOS)
  err=np.abs(np.asarray(im,dtype=float)/255-src).mean(axis=2)
  record['results'][v]={'wholeCropMAE':float(err.mean()),'lowerProjectedMAE':float(err[roi].mean()) if roi.any() else None,'sourceNeutralMAE':float(err[neutral].mean()) if neutral.any() else None}
 results.append(record)
out={'limits':'Two independent held-out panorama crops. Lower projection includes occluders; fixed neutral source mask excludes green and dark foreground but does not establish semantics. Limited visible lower architecture. Historical prior is inferred, not current dusk evidence.','views':results}
(R/'hotel-lower-dusk-evaluation-public.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
