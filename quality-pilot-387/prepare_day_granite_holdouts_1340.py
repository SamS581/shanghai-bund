"""Freeze actual native lower-ground crop and light/dark slab interior
evaluation masks from two untouched-color public reserves. No appearance
fit from these images; candidate scale/color set from TRAIN originals."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/original-granite-1336');d=p/'refs-1340';d.mkdir(exist_ok=True);Q=json.load(open('private-day-holdout/manifest.json'))['views'];rows=[]
# Native source coordinates. Avoid visible grout lines for the micrograin
# interior submasks; entire lower static region gets separate RGB metric.
S={0:{'light':[(110,850,280,910),(440,1015,570,1095),(760,880,865,940)],'dark':[(1360,1030,1510,1128)]},3:{'light':[(150,985,275,1080),(780,845,905,915),(925,1000,1040,1090)],'dark':[(1160,905,1240,1110)]}}
for i,B in S.items():
 q=Q[i];assert q['role']=='holdout' and q['provenance']=='public' and q['size']==[1536,1152];im=Image.open(Path('private-day-holdout/holdout/images')/q['name']).convert('RGB');crop=[0,780,1536,1152];c=im.crop(tuple(crop));k=f'held-{i:02d}';c.save(d/(k+'-ref.png'));m={}
 masks={'whole':[(10,850,1525,1140)],**B}
 for key,boxes in masks.items():
  a=Image.new('L',c.size);g=ImageDraw.Draw(a)
  for x,y,X,Y in boxes:g.rectangle((x,y-780,X,Y-780),fill=255)
  a.save(d/(k+'-'+key+'-mask.png'));m[key]=int((np.asarray(a)>0).sum())
 rows.append({'case':k,'sourceIndex':i,'cropNativePx':crop,'fullSize':[1536,1152],'maskPixels':m,'limits':'Actual heldout static ground crop; light and dark slab masks fixed before rendering, no reserve color fitting.'})
(d/'refs-private.json').write_text(json.dumps(rows,indent=2));print(rows)
