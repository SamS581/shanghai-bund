"""Actual rendered held-out ground comparison; fixed mask from prior whole
photo holdout and no refitting based on either test."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
qa=Path('quality-pilot-387/ground-qa-419');rows=[];mont=Image.new('RGB',(3*384,2*410),'white');d=ImageDraw.Draw(mont)
for j,t in enumerate(['08','09']):
 label=f'tile-{t}-held-0';ref=Image.open(qa/(t+'-'+label+'-ref.png')).convert('RGB');refa=np.asarray(ref,float)/255.;m=np.asarray(Image.open(qa/(t+'-'+label+'-mask.png')).convert('L'))>127
 mont.paste(ref.resize((384,384),Image.Resampling.LANCZOS),(0,j*410));d.text((8,j*410+386),'Wholly withheld photo | '+label,fill='black');r={'case':label,'maskPixels':int(m.sum())}
 for k,var in enumerate(['baseline','candidate'],1):
  f=qa/(label+'-'+var+'.png');img=Image.open(f).convert('RGB');a=np.asarray(img.resize(ref.size,Image.Resampling.LANCZOS),float)/255.;r[var]={'staticGroundMAE':float(np.abs(a-refa)[m].mean()),'wholeMAE':float(np.abs(a-refa).mean())};mont.paste(img,(k*384,j*410));d.text((k*384+8,j*410+386),var+' actual render',fill='black')
 rows.append(r)
mont.save(qa/'comparison.jpg',quality=90);report={'cases':rows,'limits':'Native texture weights vs zero; same physical materials/geometry and actual camera. Two heldout images at capture height; not walking-eye quality test. Static reference masks fixed before render. Different samples and direct light noise may contribute.'};(qa/'evaluation.json').write_text(json.dumps(report,indent=2));print(report)
