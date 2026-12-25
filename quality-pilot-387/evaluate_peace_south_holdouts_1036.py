from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent;s=p/'peace-body-1022';d=p/'peace-body-1027-actual';rows=[];grid=Image.new('RGB',(900*3,750*2))
def rgb(im):return np.asarray(im.convert('RGB'),dtype='f4')/255.
for i,k in enumerate(['holdout--139','holdout--83']):
 ref=Image.open(s/(k+'-private.png')).convert('RGB').resize((900,750),Image.Resampling.LANCZOS);roi=np.array(Image.open(s/(k+'-south-roi-1036.png')).resize((900,750),Image.Resampling.NEAREST))>0;A=Image.open(d/(k+'-base-oidn.png')).convert('RGB');B=Image.open(d/(k+'-southnative-oidn.png')).convert('RGB')
 a=np.abs(rgb(A)-rgb(ref)).mean(2);b=np.abs(rgb(B)-rgb(ref)).mean(2);rows.append({'case':k,'fixedRoiPixels':int(roi.sum()),'baseFixedRoiMAE':float(a[roi].mean()),'candidateFixedRoiMAE':float(b[roi].mean()),'baseWholeMAE':float(a.mean()),'candidateWholeMAE':float(b.mean())})
 for j,(label,im) in enumerate([('Actual reserved photo',ref),('Previous physical render',A),('Native south wall candidate',B)]):
  ImageDraw.Draw(im).text((5,5),label,fill='white',stroke_width=2,stroke_fill='black');grid.paste(im,(900*j,750*i))
grid.save(d/'south-wall-1036-comparison-private.jpg',quality=93);(d/'south-wall-1036-evaluation-public.json').write_text(json.dumps({'rows':rows,'selectedForDuskWIP':all(q['candidateFixedRoiMAE']<q['baseFixedRoiMAE'] and q['candidateWholeMAE']<=q['baseWholeMAE']+.001 for q in rows),'limits':'Actual held-out camera RGB comparison; source window state dynamic. New geometry not claimed.'},indent=2));print(rows)
