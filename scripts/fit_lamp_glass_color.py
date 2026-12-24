"""Measured vertical lamp-glass emitted color from four training-only
source crop observations; excludes the dark rim and metal. Stored as an
appearance profile, not a physical radiometric measurement."""
from PIL import Image
import json,numpy as np
from pathlib import Path
m=json.load(open('lamp-fixture-profile-240.json'));values=[]
for r in m['measurements']:
 im=np.asarray(Image.open(next(Path('lamp-profile-crops').glob(f"{r['index']:02d}-{r['id']}.jpg"))).convert('RGB'))
 x,y,X,Y=r['boundsXYXY'];w=X-x;h=Y-y;rows=[]
 for t in np.linspace(.08,.92,9):
  yy=int(round(y+(1-t)*h));xx=int((x+X)/2);patch=im[yy-1:yy+2,xx-max(2,int(w*.18)):xx+max(2,int(w*.18))+1];rows.append(np.median(patch.reshape(-1,3),axis=0))
 values.append(rows)
col=np.median(values,axis=0)
json.dump({'source':'Mapillary CC BY-SA4.0 original rectified training lamp crops','verticalNormalized':np.linspace(.08,.92,9).tolist(),'RGB':col.tolist(),'sampleCount':len(values),'limits':'Observed camera RGB, not calibrated spectral or physical emission. Saturated highlights still photographic appearance.'},open('lamp-glass-color-profile.json','w'),indent=2)
