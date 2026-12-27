"""Fixed source-only water polygon, actual same-camera raw renders.
No color or geometry fit on reserve57; rejected if worsened."""
from PIL import Image,ImageDraw
import numpy as np,json
from pathlib import Path
j=Path('quality-pilot-387/journey-expansion-1493')
ps=[j/'signal-reintegrated-context-1941/north-context-reserve57-private.png',j/'signal-north-canopy-render-1947/source57-candidate.png',j/'signal-north-water-1949/source57-physical-water.png']
imgs=[np.asarray(Image.open(p).convert('RGB'),float)/255 for p in ps]
H,W=imgs[0].shape[:2];m=Image.new('L',(W,H));ImageDraw.Draw(m).polygon([(int(x*W/420),int(y*H/300)) for x,y in [(291,163),(412,164),(416,241),(329,204),(291,190)]],fill=255);m=np.asarray(m)>0
out={'limits':'One local whole-photo reserve; approximate source-only water polygon avoids outer sky, rail and near foreground. Actual same-camera raw RGB, no reserve fit. Does not measure dynamics or full realism.','pixels':int(m.sum()),'results':{}}
for key,im in zip(['source','prior','noEmission'],imgs):
 out['results'][key]={'medianRGB':np.median(im[m],axis=0).tolist(),'MAE':float(np.mean(abs(im[m]-imgs[0][m]))),'lumaStd':float(np.std(im[m]@np.array([.2126,.7152,.0722])))}
out['selected']=bool(out['results']['noEmission']['MAE']<out['results']['prior']['MAE'])
(j/'signal-north-water-1949/water-physical-evaluation-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
