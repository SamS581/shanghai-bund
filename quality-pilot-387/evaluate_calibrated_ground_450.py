"""Actual same-camera frozen held-out physical ground color benchmark.
Material calibration uses only the separate training cameras."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');qa=p/'ground-qa-450';rows=[];mont=Image.new('RGB',(4*384,2*410),'white');d=ImageDraw.Draw(mont)
for j,t in enumerate(['08','09']):
 label=f'tile-{t}-held-0';old=p/'ground-qa-419';ref=Image.open(old/(t+'-'+label+'-ref.png')).convert('RGB');refa=np.asarray(ref,float)/255.;m=np.asarray(Image.open(old/(t+'-'+label+'-mask.png')).convert('L'))>127
 mont.paste(ref.resize((384,384),Image.Resampling.LANCZOS),(0,j*410));d.text((8,j*410+386),'Whole-photo holdout | '+label,fill='black');r={'case':label,'maskPixels':int(m.sum())}
 for k,(folder,var) in enumerate([(p/'ground-qa-443','radiance'),(p/'ground-qa-443','albedo'),(qa,'calibrated-albedo')],1):
  img=Image.open(folder/(label+'-'+var+'.png')).convert('RGB');a=np.asarray(img.resize(ref.size,Image.Resampling.LANCZOS),float)/255.;r[var]={'groundMAE':float(np.abs(a-refa)[m].mean()),'wholeMAE':float(np.abs(a-refa).mean())};mont.paste(img,(k*384,j*410));d.text((k*384+8,j*410+386),var+' actual render',fill='black')
 rows.append(r)
mont.save(qa/'comparison.jpg',quality=91);report={'cases':rows,'limits':'Training-only calibration, shared physical geometry and lights, frozen holdout masks. Mixed results against original radiance; do not globally select from two cases.'};(qa/'evaluation.json').write_text(json.dumps(report,indent=2));print(report)
