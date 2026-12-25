"""Actual fixed geometry cap comparison. Holdout ROI fixed before render,
plus walking-height comparison with no matched reference."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'peace-rear-cap-978-actual';q=p/'peace-rear-cap-977'
A=Image.open(q/'reserve-native-978-private.png').convert('RGB');m=np.asarray(Image.open(q/'fixed-cap-roi-978-private.png'))>0
grid=Image.new('RGB',(1920,1008),'#222');dr=ImageDraw.Draw(grid);grid.paste(A,(0,26));dr.text((5,5),'Independent source',fill='white')
rows={}
for i,v in enumerate(['base','candidate']):
 B=Image.open(d/f'reserve-{v}-oidn.png').convert('RGB');E=Image.open(d/f'eye-{v}-oidn.png').convert('RGB')
 grid.paste(B,((i+1)*640,26));dr.text(((i+1)*640+5,5),v+' actual source-camera render',fill='white')
 grid.paste(E,(i*640,368));dr.text((i*640+5,350),v+' actual translated day walking view',fill='white')
 err=np.abs(np.asarray(A,dtype='f4')-np.asarray(B,dtype='f4'))/255.;rows[v]={'fixedCapRoiMeanAbsoluteError':float(err[m].mean()),'wholeFrameMAE':float(err.mean())}
grid.save(d/'actual-proof-private.jpg',quality=94);(d/'evaluation-public.json').write_text(json.dumps({'views':rows,'fixedPixels':int(m.sum()),'limits':'Night/dusk source photo independent, eye render no matched source. Actual physical cap geometry; compare images visually before selecting.'},indent=2));print(rows)
