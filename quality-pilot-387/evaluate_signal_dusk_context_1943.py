"""Fixed source57 skyline masks on actual raw same-camera renders; local integration reserve.
Pixel errors measure appearance only, not photorealism or absolute geometry validity.
"""
from pathlib import Path
from PIL import Image
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-reintegrated-context-1941'
a=np.asarray(Image.open(O/'north-context-reserve57-private.png').convert('RGB'),float)/255
b=np.asarray(Image.open(O/'dusk-reserve57-baseline.png').convert('RGB'),float)/255
c=np.asarray(Image.open(O/'dusk-reserve57.png').convert('RGB'),float)/255
assert a.shape==b.shape==c.shape
m={'whole_skyline_band':[0,180,840,330],'added_historic_landmarks':[90,190,405,317],'hsbc_customs_neighborhood':[225,230,308,315],'far_magnolia_neighborhood':[666,215,712,318]}
out={}
for k,(x0,y0,x1,y1)in m.items():
 x=a[y0:y1,x0:x1];y=b[y0:y1,x0:x1];z=c[y0:y1,x0:x1];e=float(abs(y-x).mean());f=float(abs(z-x).mean());out[k]={'oldRGBMAE':e,'newRGBMAE':f,'improvementPct':100*(e-f)/max(e,1e-8),'fixedPixels':(x1-x0)*(y1-y0)}
rep={'limits':'Raw exact calibrated source57 perspective, source excluded from local context assembly. Previous project asset use unknown, not globally unseen. Static skyline-region masks, no fitting against evaluation. Source dynamic scene/lighting differs, metrics do not establish lifelike realism.','regions':out,'wholeFrameOldMAE':float(abs(a-b).mean()),'wholeFrameNewMAE':float(abs(a-c).mean())}
(O/'dusk-reserve57-context-evaluation-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
