"""Training-only projection of actual neighboring model faces onto calibrated captures."""
import json, numpy as np
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
p=Path(__file__).resolve().parent/'south-finance-981'
G=json.load(open(p/'context-ray-1000-private.json'))['geometry'];V=json.load(open(p/'views-981-private.json'))
names={'ovt-d74a338f-cec6-4e9c-99ab-167b9575f787':('A',(255,60,80)),
'446933520':('B',(50,220,200)),'1156865544':('C',(240,175,30)),'1287050298':('D',(150,180,255)),'1156865542':('E',(255,130,255)),'439877626':('F',(140,255,70))}
output=Image.new('RGB',(800*2,680*3))
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',18)
for i,q in enumerate([x for x in V if x['role']=='train'][1:]):
 im=Image.open(p/(q['name']+'-private.png')).convert('RGB');d=ImageDraw.Draw(im)
 for g in G:
  label=g['name'].split()[-1]
  if label not in names:continue
  letter,col=names[label];X=(np.array(g['V'])-q['C'])@np.array(q['R']).T;F=q['F'];H,W=q['shape'];uv=X[:,:2]/X[:,2:3]*F+[W/2,H/2]
  for face in g['F']:
   if np.any(X[face,2]<=0):continue
   P=[tuple(uv[j]) for j in face];d.line(P+[P[0]],fill=col,width=2)
  j=np.argmax(np.array(g['V'])[:,1]);d.text(tuple(uv[j]),letter,fill=col,stroke_width=2,stroke_fill=(0,0,0),font=font)
 d.text((10,10),q['name'],font=font,fill='white',stroke_width=2,stroke_fill='black')
 output.paste(im,(i%2*800,i//2*680))
output.save(p/'context-training-projection-1010-private.jpg',quality=92)
