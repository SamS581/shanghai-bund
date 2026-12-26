import json,numpy as np
from pathlib import Path
O=Path(__file__).resolve().parent;pred=json.load(open(O/'grade-whole-projections-private.json'))
# Explicitly manual point clicks on reserved source crops, not used for fitting.
obs={'87':{'band_end_far':[379.,507.],'band_end_near':[468.,616.],'cover_far_left':[606.,531.],'cover_far_right':[636.,522.],'cover_near_left':[628.,547.],'cover_near_right':[658.,535.],'plant_cover_far_left':[628.,341.],'plant_cover_far_right':[643.,337.],'plant_cover_near_left':[653.,354.],'plant_cover_near_right':[671.,350.]},'92':{'plant_cover_far_left':[676.,365.],'plant_cover_far_right':[698.,366.],'plant_cover_near_left':[668.,382.],'plant_cover_near_right':[694.,383.]}}
rr=[]
for i,p in obs.items():
 e=np.array([np.array(x)-pred[i][k]for k,x in p.items()]);shift=np.median(e,axis=0);rr.append(dict(reserveIndex=int(i),matchedPoints=len(p),rawMedianPx=float(np.median(np.linalg.norm(e,axis=1))),medianCommonImageOffsetXY=shift.tolist(),translationRemovedMedianPx=float(np.median(np.linalg.norm(e-shift,axis=1)))));print(rr[-1])
(O/'grade-whole-validation-public.json').write_text(json.dumps({'sourceCrop':[1080,720,850],'rows':rr,'limits':'Registered whole-photo poses unrefined; raw reprojection errors include pose. Translation removal diagnostic only, not calibrated ground or independent placement. Reserve82 and97 occlusion prevented reliable matching. Geometry not changed based on reserve.'},indent=2))
