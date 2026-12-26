"""Actual translated view comparison with same earlier whole-window night.
No matched reference at exact walking position; visual evidence only."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'terminal-1175-actual';cases=['magnolia-eye-night','central-north-night'];proof=Image.new('RGB',(1536,2*540),'#222');D=ImageDraw.Draw(proof);rows=[]
for i,k in enumerate(cases):
 f=d/'terminal'/f'{k}-oidn.png'
 if not f.is_file():continue
 a=Image.open(p/'north-night-1164-actual/whole-windows'/f'{k}-oidn.png').convert('RGB');b=Image.open(f).convert('RGB');A=np.array(a,dtype='f4')/255;B=np.array(b,dtype='f4')/255;proof.paste(a,(0,i*540));proof.paste(b,(768,i*540));D.text((4,i*540+516),k+' | prior north lighting',fill='white');D.text((772,i*540+516),'curved physical terminal glass',fill='white')
 rows.append({'case':k,'matchedReference':False,'wholeFrameMeanRGBChange':float(np.abs(A-B).mean()),'visiblePixelsChangedByMoreThanPoint1':int((np.abs(A-B).mean(-1)>.1).sum())})
proof.save(d/'comparison-1175-private.jpg',quality=94);rep={'rows':rows,'limits':'Fixed virtual eye-height camera, no matching real night source. Descriptive pixel change, not photometric error. Actual physical candidate subject to independent source silhouette and appearance checks.'};(d/'evaluation-1175-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
