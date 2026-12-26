"""Freeze two native public whole-photo appearance reserve crop references
and fixed lamp/stone target regions. Previously corrected pose uses fixture
centers (geometry control only); no source color is used to fit candidates."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/near-lamp-stone-1320');d=p/'actual-refs-1323';d.mkdir(exist_ok=True);Q=json.load(open('private-day-holdout/manifest.json'))['views']
# Bounds and static evaluation ROIs in native 512x384 reference scale,
# expand ×3 to native 1536x1152. Entire source photos excluded from fitting.
A={0:{'crop':[389,130,455,231],'head':[411,139,436,169],'pier':[412,198,443,217]},3:{'crop':[190,112,264,247],'head':[216,121,243,156],'pier':[216,206,251,234]}}
rows=[]
for i,q in A.items():
 r=Q[i];assert r['role']=='holdout' and r['provenance']=='public' and r['size']==[1536,1152];im=Image.open(Path('private-day-holdout/holdout/images')/r['name']).convert('RGB');assert im.size==(1536,1152);x0,y0,x1,y1=[int(x*3) for x in q['crop']];crop=im.crop((x0,y0,x1,y1));crop.save(d/f'held-{i:02d}-ref.png')
 mask={}
 for k in ['head','pier']:
  a,b,c,e=[int(x*3) for x in q[k]];m=Image.new('L',crop.size);ImageDraw.Draw(m).rectangle((a-x0,b-y0,c-x0,e-y0),fill=255);m.save(d/f'held-{i:02d}-{k}-mask.png');mask[k]=int((np.array(m)>0).sum())
 rows.append({'case':f'held-{i:02d}','sourceIndex':i,'cropNativePx':[x0,y0,x1,y1],'fullSize':[1536,1152],'reference':f'held-{i:02d}-ref.png','maskPixels':mask,'limits':'Native true crop of registered public appearance reserve. Geometry-only calibration includes nearest fixture center; shape/material appearance withheld.'})
(d/'refs-private.json').write_text(json.dumps(rows,indent=2));print(rows)
