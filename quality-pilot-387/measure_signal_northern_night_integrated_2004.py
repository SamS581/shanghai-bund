"""Broad source-photo night pavement luminance comparison; exact pixel
correspondence is not claimed due independent camera optics and moving
visitors. Training source0/2 and source5 reserved from this light fit."""
from pathlib import Path
import numpy as np,cv2,json
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';D=json.loads((R/'nearby-night-geographic-priors-private.json').read_text())['anchors'];report={}
for i in (0,2,5):
 im=cv2.resize(cv2.imread(str(J/'signal-day-night-source-audit-1689/acquired-lighting-private'/D[i]['file']))[...,::-1],(650,488),interpolation=cv2.INTER_AREA).astype(np.float32)/255
 # Fixed central foreground pavement appearance region, avoiding the lower
 # near-river black void and top sky/lamps. People remain a limitation.
 h,w=im.shape[:2];roi=(slice(int(h*.73),int(h*.94)),slice(int(w*.35),int(w*.78)))
 def stats(a):
  p=a[roi];v=p@np.array([.2126,.7152,.0722]);return {'medianLuma':float(np.median(v)),'p25':float(np.quantile(v,.25)),'p75':float(np.quantile(v,.75)),'p90':float(np.quantile(v,.9)),'medianRGB':np.median(p.reshape(-1,3),0).tolist()}
 q={'sourceRole':'reservedLocalLightFit' if i==5 else 'lightFitTraining','source':stats(im)}
 for v in ('prior','lamp3x','integrated'):
  f=R/f'northern-night-recheck-{i}-{v}-private.png'
  if not f.exists():continue
  p=cv2.imread(str(f))[...,::-1].astype(np.float32)/255;q[v]=stats(p);q[v]['medianLumaAbsError']=abs(q[v]['medianLuma']-q['source']['medianLuma'])
 report[str(i)]=q;print(i,q)
(R/'northern-night-pavement-luma-public.json').write_text(json.dumps({'limits':'Broad normalized photo/display luma, not calibrated lumens or exact pixels. Nearby separate night source camera geographic/angular prior, moving people, unknown exposure; train0/2 and local reserve5. Fixed foreground region for all renders.', 'views':report},indent=2))
