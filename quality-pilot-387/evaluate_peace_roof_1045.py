"""Frozen exact existing east triangle in two reserved actual photographs."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFilter
p=Path(__file__).resolve().parent;s=p/'peace-body-1022';d=p/'peace-body-1027-actual';Q={q['name']:q for q in json.load(open(s/'views-1022-private.json'))};G=next(q for q in json.load(open(p/'west-context-959-faces-private.json')) if q['object']=='landmark 177998986 part 3');P=np.array(G['verticesWorldM'])[G['faces'][0]];rows=[];grid=Image.new('RGB',(900*3,750*2))
def rgb(im):return np.asarray(im.convert('RGB'),dtype='f4')/255.
for i,k in enumerate(['holdout--139','holdout--83']):
 q=Q[k];ref=Image.open(s/(k+'-private.png')).convert('RGB').resize((900,750),Image.Resampling.LANCZOS);v=(P-q['C'])@np.array(q['R']).T;uv=(v[:,:2]/v[:,2:]*q['F']+np.array(q['shape'][::-1])/2)*.75;mask=Image.new('L',(900,750));ImageDraw.Draw(mask).polygon([tuple(a) for a in uv],fill=255);roi=np.array(mask.filter(ImageFilter.MinFilter(5)))>0
 A=Image.open(d/(k+'-base-oidn.png')).convert('RGB');B=Image.open(d/(k+'-roofnative-oidn.png')).convert('RGB');a=np.abs(rgb(A)-rgb(ref)).mean(2);b=np.abs(rgb(B)-rgb(ref)).mean(2);rows.append({'case':k,'fixedRoiPixels':int(roi.sum()),'baseFixedRoiMAE':float(a[roi].mean()),'candidateFixedRoiMAE':float(b[roi].mean()),'baseWholeMAE':float(a.mean()),'candidateWholeMAE':float(b.mean())})
 for j,(label,im) in enumerate([('Actual reserved photo',ref),('Previous physical render',A),('Native east roof candidate',B)]):
  ImageDraw.Draw(im).text((5,5),label,fill='white',stroke_width=2,stroke_fill='black');grid.paste(im,(900*j,750*i))
grid.save(d/'roof-1045-comparison-private.jpg',quality=93);(d/'roof-1045-evaluation-public.json').write_text(json.dumps({'rows':rows,'selectedForDuskWIP':all(q['candidateFixedRoiMAE']<q['baseFixedRoiMAE'] and q['candidateWholeMAE']<=q['baseWholeMAE']+.001 for q in rows),'limits':'Actual withheld source-camera RGB of fixed east roof face. Other faces not altered, geometry unchanged.'},indent=2));print(rows)
