"""Fixed masks selected from whole reference only for local material reserve test.
Rows 69 and 70 excluded from new stone material/stripe fitting; not globally
withheld from earlier scene work. Geometry mismatch remains visible."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import gaussian_filter
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-upper-paving-material-1735';O=J/'signal-native-stone-render-1737'
# Fixed source-visible paving rectangles away from reference people/stairs. 
# Existing render may have different occlusion; report diagnostic not calibrated similarity.
boxes={69:[[185,305,285,375],[377,313,469,438],[88,522,239,624],[374,514,478,615]],70:[[251,287,389,351],[243,358,398,414],[224,440,366,478],[204,509,341,600]]}
rows=[]
for i,rs in boxes.items():
 if not (O/f'reserve{i}-candidate.png').exists():continue
 ref=np.asarray(Image.open(A/f'reserve{i}-actual-stone-photo-private.jpg').convert('RGB'),dtype=float)/255
 mask=np.zeros(ref.shape[:2],bool)
 for x0,y0,x1,y1 in rs:mask[y0:y1,x0:x1]=1
 rr={'view':i,'boxes':rs,'pixels':int(mask.sum()),'variants':{}}
 Y=ref@np.array([.2126,.7152,.0722]);rr['sourceMedianRGB']=np.median(ref[mask],0).tolist();rr['sourceHighPassLumaStd']=float((Y-gaussian_filter(Y,3.))[mask].std())
 for k in ['baseline','candidate']:
  im=np.asarray(Image.open(O/f'reserve{i}-{k}.png').convert('RGB'),dtype=float)/255;I=im@np.array([.2126,.7152,.0722]);rr['variants'][k]={'fixedPixelMAE':float(np.abs(im-ref)[mask].mean()),'broad5pxMAE':float(np.abs(gaussian_filter(im,(5,5,0))-gaussian_filter(ref,(5,5,0)))[mask].mean()),'medianRGB':np.median(im[mask],0).tolist(),'highPassLumaStd':float((I-gaussian_filter(I,3.))[mask].std())}
 rows.append(rr)
rep={'limits':'Local source-photo color checks exclude new material fitting; static rectangle only; not globally withheld photos, photometric calibration or geometry validation. Missing staircase and actual differing pedestrians are visible independently of paving. Raw noise may inflate high-pass metric.','rows':rows}
(O/'native-stone-eval-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
