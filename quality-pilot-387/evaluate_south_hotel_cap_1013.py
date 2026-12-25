"""Fixed geometry-change region comparison, plus whole frame. Uses actual OIDN outputs."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent;d=p/'south-finance-988-actual';s=p/'south-finance-981'
def rgb(f):return np.array(Image.open(f).convert('RGB'),dtype=np.float32)/255
rows=[];grid=Image.new('RGB',(2400,1360))
for i,k in enumerate(['holdout-143','holdout-229']):
 ref=rgb(s/(k+'-private.png'));a=rgb(d/(k+'-base-oidn.png'));b=rgb(d/(k+'-hotelcap-oidn.png'));m=np.array(Image.open(s/(k+'-hotel-cap-roi-1012.png')))>0
 ea=np.abs(a-ref).mean(2);eb=np.abs(b-ref).mean(2);rows.append({'case':k,'fixedRoiPixels':int(m.sum()),'baseRoiMAE':float(ea[m].mean()),'capRoiMAE':float(eb[m].mean()),'baseWholeMAE':float(ea.mean()),'capWholeMAE':float(eb.mean()),'baseReports':json.load(open(d/(k+'-base-report.json'))),'capReports':json.load(open(d/(k+'-hotelcap-report.json')))})
 for j,(label,x) in enumerate([('Actual withheld photo',ref),('Previous physical scene',a),('Candidate height cap',b)]):
  im=Image.fromarray(np.uint8(x*255));ImageDraw.Draw(im).text((10,10),label,fill='white',stroke_width=2,stroke_fill='black');grid.paste(im,(800*j,680*i))
grid.save(d/'hotel-cap-1013-comparison-private.jpg',quality=91)
(d/'hotel-cap-1013-evaluation-public.json').write_text(json.dumps({'rows':rows,'selected':all(r['capRoiMAE']<r['baseRoiMAE'] and r['capWholeMAE']<=r['baseWholeMAE']+.003 for r in rows),'limits':'Frozen candidate; actual photo comparison at two matched holdout cameras. No guarantee of unseen geometry.'},indent=2))
print(rows)
