"""Fixed held-out tower bounding windows chosen from source-only crop; actual
baseline/candidate. Qualify only if visual shape and fixed regions improve."""
from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np
p=Path('quality-pilot-387');d=p/'south-finance-988-actual';s=p/'south-finance-981'
boxes={'holdout-143':(320,130,422,420),'holdout-229':(307,85,438,445)}
rows=[];out=Image.new('RGB',(2400,2*704),'#222');g=ImageDraw.Draw(out)
for j,(k,b) in enumerate(boxes.items()):
 a=Image.open(s/(k+'-private.png')).convert('RGB');out.paste(a,(0,j*704+24));g.text((5,j*704+3),k+' actual independent source',fill='white')
 x=np.asarray(a,float)/255.;q={}
 for i,v in enumerate(['base','candidate']):
  im=Image.open(d/(k+'-'+v+'-oidn.png')).convert('RGB');out.paste(im,((i+1)*800,j*704+24));g.text(((i+1)*800+5,j*704+3),v+' actual render',fill='white')
  e=np.abs(np.asarray(im,float)/255.-x);x0,y0,x1,y1=b;q[v]={'fixedTowerMAE':float(e[y0:y1,x0:x1].mean()),'wholeMAE':float(e.mean())}
 rows.append({'case':k,'fixedRoi':b,**q})
out.save(d/'comparison-proof-private.jpg',quality=94);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Matched whole-photo reserve views. Two held-out tower ROIs fixed before render. Compare apparent geometry, foreground occlusion and textures.'},indent=2));print(rows)
