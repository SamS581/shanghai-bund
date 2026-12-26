"""Conservative expanded geometric ground-only masks on 17 public TRAIN
promenade views, manually inspected at 360x270. Explicitly remove people,
rail, plants, and fixtures; masks do not use any whole-photo reserve.
These candidate pixels still need multi-camera agreement before texturing."""
from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');o=p/'ground-masks-1356';o.mkdir(exist_ok=True)
# top ground boundary at four x landmarks; intentionally set below visible
# floor/rail transition, moving people boxes clipped with extra margin.
G={
 'new-00':([151,153,150,155],[(136,128,180,178),(191,128,224,173),(247,128,278,159),(310,128,360,171)]),
 'new-01':([159,156,155,157],[(22,128,100,197),(181,126,210,166),(265,126,286,168),(307,126,345,190)]),
 'new-03':([159,158,158,164],[(67,128,118,172),(172,125,208,182),(276,130,300,168),(333,125,360,218)]),
 'new-04':([159,158,159,162],[(0,127,44,173),(91,125,132,188),(244,125,291,247),(307,127,333,170)]),
 'new-05':([158,159,161,161],[(25,128,65,202),(197,125,250,233),(294,126,328,164)]),
 'new-06':([159,159,159,162],[(108,126,135,185),(132,118,184,270),(247,126,275,166),(290,126,314,165)]),
 'new-08':([171,169,166,174],[(0,128,47,183),(140,126,189,177),(281,125,327,184)]),
 'new-09':([174,172,170,175],[(3,124,77,187),(138,124,166,175),(193,125,220,175)]),
 'new-10':([170,167,167,169],[(4,124,70,201),(79,124,110,177),(223,126,245,174),(279,126,313,177)]),
 'new-11':([160,163,177,197],[(14,124,80,190),(100,126,153,179),(284,126,313,190)]),
 'new-13':([159,159,175,212],[(143,125,174,218),(192,125,217,220),(235,125,278,209),(312,125,360,210)]),
 'old-00':([154,153,150,158],[(91,125,122,168),(137,125,169,179),(187,124,211,175),(247,124,277,170),(283,124,310,171),(326,125,360,171)]),
 'old-01':([154,152,151,158],[(36,125,64,176),(68,125,99,185),(101,125,126,176),(129,125,165,175),(205,125,240,170),(279,125,307,167)]),
 'old-02':([157,154,152,159],[(3,125,25,182),(33,125,70,184),(72,125,93,176),(104,125,144,173),(187,125,211,170),(270,125,307,167)]),
 'old-03':([160,160,174,201],[(0,120,38,218),(64,125,88,185),(101,125,129,190),(149,125,178,184),(220,125,243,179)]),
 'old-04':([160,161,176,200],[(0,120,46,223),(78,125,101,188),(113,125,145,193),(160,125,180,182),(225,125,252,185)]),
 'old-05':([162,160,179,208],[(35,120,80,225),(91,125,108,187),(127,125,157,193),(175,125,209,191),(242,125,267,189)])}
D=json.load(open(p/'input-1349-private.json'));rows=[q for q in D if q['group']=='wp'];assert len(rows)==len(G)==17
for k in range(0,len(rows),6):
 part=rows[k:k+6];proof=Image.new('RGB',(3*360,2*290),'#222');d=ImageDraw.Draw(proof)
 for j,q in enumerate(part):
  name=q['name'];key=Path(name).stem;ys,boxes=G[key];f=o/(name+'.png');f.parent.mkdir(exist_ok=True);w,h=2016,1512;m=Image.new('L',(w,h));dr=ImageDraw.Draw(m);xv=[0,120,240,360];poly=[(x*w/360,y*h/270) for x,y in zip(xv,ys)]+[(w,h),(0,h)];dr.polygon(poly,fill=255)
  for x,y,X,Y in boxes:dr.rectangle((x*w/360,y*h/270,X*w/360,Y*h/270),fill=0)
  m.save(f);im=Image.open(p/'images'/name).resize((360,270));a=np.array(im);M=np.array(m.resize((360,270),Image.Resampling.NEAREST))>0;a[~M]=(a[~M]*.25).astype('u1');x=j%3*360;y=j//3*290;proof.paste(Image.fromarray(a),(x,y));d.text((x+4,y+271),name,fill='white')
 proof.save(o/f'ground-train-mask-{k//6}-1356-private.jpg',quality=91)
(o/'mask-1356-public.json').write_text(json.dumps({'trainImages':len(rows),'limits':'Manually inspected conservative ground region, with enlarged actual moving people boxes and sloping floor boundary. No color reserve images. Geometry projection and cross-camera consistency still required.'},indent=2))
