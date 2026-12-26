"""Estimate lower shaft color from source training crops only, avoiding
bright adjacent lamps, sky, and unsupported claims of exact texture."""
from pathlib import Path
import numpy as np,json
from PIL import Image
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');Q=json.load(open(p/'views-private.json'))
bands=np.array([[359,430,475],[355,428,473],[359,429,469],[366,430,468],[358,430,464],[379,446,460],[391,450,457]])
rows=[]
for q,(l,r,y) in zip(Q,bands):
 im=np.array(Image.open(p/(q['name']+'-private.png')).convert('RGB'),'f4')/255;x0=l+int((r-l)*.35);x1=l+int((r-l)*.60);I=im[y+9:y+29,x0:x1];c=np.median(I,axis=(0,1));rows.append({'source':q['name'],'sourceBox':[int(x0),int(y+9),int(x1),int(y+29)],'medianSRGB':c.tolist(),'colorDeviation':float(I.std(axis=(0,1)).mean())})
# Visible source appearance varies with exposure and occluding structures.
# Median per camera robustly rejects brighter and darker late capture outliers.
colors=np.array([r['medianSRGB'] for r in rows]);med=np.median(colors,axis=0);rep={'rows':rows,'medianSRGB':med.tolist(),'limits':'Visible lower shaft source color proxy, not exact registered texture. Nearby occlusion/exposure variation explicitly present; fallback geometry remains modeled. Whole-photo reserve excluded.'};(p/'lot91-lower-palette-1265-public.json').write_text(json.dumps(rep,indent=2));print(rep['medianSRGB'])
