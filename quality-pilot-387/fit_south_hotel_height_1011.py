"""Conservative source sky contradiction audit for the mapped southern hotel shell.
Training-only cap; no photo color projection. A visible sky contradiction is
evidence that the extruded shell is too large, not evidence of the hidden roof."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent/'south-finance-981'
G=json.load(open(p/'context-ray-1000-private.json'))['geometry']
g=next(x for x in G if x['name']=='solid building ovt-d74a338f-cec6-4e9c-99ab-167b9575f787')
V=np.array(g['V']);maxY=V[:,1].max();Q={x['name']:x for x in json.load(open(p/'views-981-private.json'))};FNT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16)
# Rectangles wholly inside unobstructed sky between the left city context and the finance tower.
# Chosen using training photographs only. Reserve masks are defined separately after cap freeze.
train={'train-18':(280,319,322,360),'train-59':(279,315,321,363),'train-100':(273,315,319,367),'train-150':(268,309,315,374),'train-191':(255,300,310,376),'train-235':(242,300,307,382)}
def coverage(q,cap):
 vv=V.copy();vv[np.isclose(vv[:,1],maxY),1]=cap
 X=(vv-np.array(q['C']))@np.array(q['R']).T
 H,W=q['shape'];uv=X[:,:2]/X[:,2:3]*q['F']+[W/2,H/2]
 m=Image.new('L',(W,H));d=ImageDraw.Draw(m)
 for f in g['F']:
  if np.all(X[f,2]>0):d.polygon([tuple(uv[j]) for j in f],fill=255)
 return np.array(m)>0,uv
def count(m,rect):
 x,y,X,Y=rect;return int(m[y:Y,x:X].sum())
caps=[]
for cap in np.arange(50.,100.201,.25):
 r={k:count(coverage(Q[k],cap)[0],rect) for k,rect in train.items()}
 caps.append({'capM':float(cap),'skyHits':r,'total':sum(r.values())})
# Max cap with at most 1% contamination of conservative sky rectangles.
trainPixels=sum((X-x)*(Y-y) for x,y,X,Y in train.values());qual=[r for r in caps if r['total']<=.01*trainPixels]
cap=max(r['capM'] for r in qual)
before={k:count(coverage(Q[k],maxY)[0],rect) for k,rect in train.items()}
after={k:count(coverage(Q[k],cap)[0],rect) for k,rect in train.items()}
out={'object':g['name'],'mappedId':446933545,'oldTopM':float(maxY),'capM':cap,'trainingSkyPixels':trainPixels,'trainingSkyHitsBefore':before,'trainingSkyHitsAfter':after,'beforeTotal':sum(before.values()),'afterTotal':sum(after.values()),'trainRectangles':train,'limits':'Only conservative visible-sky upper bound; does not determine true roof or hidden facades. Height not selected until held-out actual render. Overture/OSM footprint identity via approximately 1.3m shift.'}
(p/'hotel-cap-1011-public.json').write_text(json.dumps(out,indent=2))
grid=Image.new('RGB',(800*2,680*3))
for i,(k,rect) in enumerate(train.items()):
 im=Image.open(p/(k+'-private.png')).convert('RGB');d=ImageDraw.Draw(im);d.rectangle(rect,outline='yellow',width=2)
 for val,col in [(maxY,(255,55,75)),(cap,(50,255,110))]:
  _,uv=coverage(Q[k],val)
  for face in g['F']:
   coords=[tuple(uv[j]) for j in face];d.line(coords+[coords[0]],fill=col,width=2)
 d.text((10,10),f'{k} old red / cap green / sky yellow',font=FNT,fill='white',stroke_width=2,stroke_fill='black')
 grid.paste(im,(i%2*800,i//2*680))
grid.save(p/'hotel-cap-1011-training-private.jpg',quality=90)
print(out)
