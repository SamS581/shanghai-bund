"""Wholly reserved photo ridge observations, independent from geometry fit."""
import numpy as np,json
from pathlib import Path
O=Path(__file__).resolve().parent
r=json.load(open(O/'stair-whole-projections-private.json'))
# Peaks extracted before mesh tests from clear left/interior strip. The remainder of reserve87 obscured by rail/people.
obs={87:[552.,[317.,320.75,324.75,328.]],92:[589.5,[263.75,269.75,275.75,281.75,288.,294.5,300.75,307.5,314.25,321.,328.]]}
res=[]
for i,(x,y) in obs.items():
 pp=np.array([a[1]+(x-a[0])*(b[1]-a[1])/(b[0]-a[0])for a,b in r[str(i)]])[:len(y)];e=np.array(y)-pp;shift=np.median(e)
 res.append({'reserveIndex':i,'matchedConsecutiveNosingRidges':len(y),'medianAbsoluteRawPx':float(np.median(abs(e))),'meanVerticalOffsetPx':float(np.mean(e)),'medianAbsoluteAfterOffsetDiagnosticPx':float(np.median(abs(e-shift))),'observedSpacingMedianPx':float(np.median(np.diff(y))),'modelSpacingMedianPx':float(np.median(np.diff(pp)))})
 print(res[-1])
(O/'stair-whole-validation-public.json').write_text(json.dumps({'sourceFocalPixels':720,'sourceCropSize':[1080,720],'checks':res,'limits':'Whole 360 photographs not used during fit. Registered provider camera poses unrefined; raw differences include pose. Removing constant vertical offset is diagnostic only, not pose correction or independent full placement. Ridge count matches visible sequence, hidden lower flight/landing not tested. Other whole reserves side-view occlusion prevent ridge matching.'},indent=2))
