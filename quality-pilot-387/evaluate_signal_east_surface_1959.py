"""Independent photo/actual Cycles comparison for the fixed skyline trials.
The source-only connected-sky silhouette mask is computed after reconstruction.
Report both entire crop and fixed building regions; nearby lamp/poles may remain
in the source mask, no hand selection by candidate error.
"""
import json,cv2,numpy as np
from pathlib import Path
from dense_signal_east_planesweep_1958 import O,skyline_mask,load,cy
rows=[]
for i in [45,60,73,85]:
 p=O/f'east{i}-current-private.png'
 if not p.exists():continue
 current=cv2.imread(str(p)).astype(float);h,w=current.shape[:2]
 photo,_=load(i);m=skyline_mask(photo);m[int(cy-4):]=False
 m=cv2.resize(m.astype(np.uint8),(w,525),interpolation=cv2.INTER_NEAREST)[:h].astype(bool)
 a=cv2.resize(cv2.imread(str(O/f'view{i:02d}-private.jpg')),(w,525),interpolation=cv2.INTER_AREA)[:h].astype(float)
 deg={'reservedPhotoRow':i,'fixedSkylineMaskPixels':int(m.sum()),'variants':[]}
 for name in ['current','overlay','isolated','piecewise-overlay','piecewise-isolated','cells-isolated','merged-isolated','merged-gated']:
  path=O/f'east{i}-{name}-private.png'
  if not path.exists():continue
  b=cv2.imread(str(path)).astype(float);delta=np.abs(a-b).mean(2)
  deg['variants'].append({'name':name,'wholeCropRGB255MAE':float(delta.mean()),'fixedBuildingMaskRGB255MAE':float(delta[m].mean()),'baselineChangedPixelFraction':float(np.any(b!=current,axis=2).mean())})
 rows.append(deg)
print(json.dumps(rows,indent=2))
(O/'east-native-surface-evaluation-public.json').write_text(json.dumps({'limits':'Same reserved image views, actual offline Cycles, crop and source-only skyline mask. Near fixtures may remain in source mask. Numerical improvements are not a claim of realism.','rows':rows},indent=2))
