"""Independent silhouette check of the frozen south-hotel cap."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent/'south-finance-981';r=json.load(open(p/'hotel-cap-1011-public.json'))
G=json.load(open(p/'context-ray-1000-private.json'))['geometry'];g=next(x for x in G if x['name']==r['object']);V=np.array(g['V']);Q={x['name']:x for x in json.load(open(p/'views-981-private.json'))}
old=r['oldTopM'];new=r['capM'];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16)
# Fixed conservative sky rectangles hand-labelled on reserved frames only AFTER freezing candidate.
rects={'holdout-50':(280,315,320,363),'holdout-143':(267,309,314,372),'holdout-229':(244,300,308,380)}
grid=Image.new('RGB',(800*3,680));rows=[]
for i,(k,rect) in enumerate(rects.items()):
 q=Q[k];assert q['role']=='holdout';H,W=q['shape']
 masks=[]
 im=Image.open(p/(k+'-private.png')).convert('RGB');d=ImageDraw.Draw(im);d.rectangle(rect,outline='yellow',width=2)
 for cap,col in [(old,(255,55,75)),(new,(50,255,110))]:
  vv=V.copy();vv[np.isclose(vv[:,1],old),1]=cap
  X=(vv-q['C'])@np.array(q['R']).T;uv=X[:,:2]/X[:,2:3]*q['F']+[W/2,H/2]
  m=Image.new('L',(W,H));md=ImageDraw.Draw(m)
  for f in g['F']:
   pts=[tuple(uv[j]) for j in f];md.polygon(pts,fill=255);d.line(pts+[pts[0]],fill=col,width=2)
  masks.append(np.array(m)>0)
 x,y,X,Y=rect;counts=[int(m[y:Y,x:X].sum()) for m in masks]
 removed=masks[0]&~masks[1];Image.fromarray(removed.astype('uint8')*255).save(p/(k+'-hotel-cap-roi-1012.png'))
 rows.append({'case':k,'skyRect':rect,'skyPixels':(X-x)*(Y-y),'oldSkyContradiction':counts[0],'capSkyContradiction':counts[1],'removedProjectedPixels':int(removed.sum())})
 d.text((10,10),f'{k} red old / green cap / yellow sky',font=font,fill='white',stroke_width=2,stroke_fill='black');grid.paste(im,(i*800,0))
grid.save(p/'hotel-cap-1012-reserve-private.jpg',quality=90)
out={'candidateTopM':new,'rows':rows,'stagedForActualRender':all(x['capSkyContradiction']<x['oldSkyContradiction'] for x in rows),'limits':'Projection of isolated mesh, not actual occlusion or rendered RGB. Cap frozen on six training photos before reserve measurements; only an upper bound.'}
(p/'hotel-cap-1012-public.json').write_text(json.dumps(out,indent=2));print(out)
