"""Fixed independent architecture masks; compare actual physical render.
No holdout tuning. Private color comparison cropped/masked for user only."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFilter
p=Path('quality-pilot-387');qa=p/'west-qa-459';hold=json.load(open(p/'private-west-day-sources-457/holdout.json'))['sources'];result=[];panels=[]
for label in ['dusk','day-0','day-1']:
 b=qa/'baseline'/(label+'.png');c=qa/'candidate'/(label+'.png')
 if not b.exists() or not c.exists():continue
 B=Image.open(b).convert('RGB');C=Image.open(c).convert('RGB');assert B.size==C.size
 if label=='dusk':ref=Image.open(p/'west-reference.png').convert('RGB');mask=Image.open(qa/'frozen-building-mask.png').convert('L')
 else:
  ref0=Image.open(hold[int(label[-1])]['sourceFile']).convert('RGBA');ref=ref0.convert('RGB');mask=ref0.getchannel('A')
 ref=ref.resize(B.size,Image.Resampling.LANCZOS);mask=mask.resize(B.size,Image.Resampling.BOX);g=np.asarray(mask.filter(ImageFilter.MinFilter(3)))>192;assert g.sum()>100
 a=np.asarray(ref,float)/255;b0=np.asarray(B,float)/255;c0=np.asarray(C,float)/255;e0=float(abs(b0-a)[g].mean());e1=float(abs(c0-a)[g].mean());result.append({'case':label,'maskedArchitecturePixels':int(g.sum()),'baselineMAE':e0,'candidateMAE':e1,'relativeChange':(e1-e0)/e0})
 m=np.asarray(ref).copy();m[np.asarray(mask)<128]=15;ys,xs=np.where(g);bb=(max(0,int(xs.min())-8),max(0,int(ys.min())-8),min(B.width,int(xs.max())+9),min(B.height,int(ys.max())+9));panels.append((label,[Image.fromarray(m).crop(bb),B.crop(bb),C.crop(bb)]))
assert result
report={'cases':result,'limits':'Original whole-photo dusk mask and two previous owner color holdouts, actual render in same camera. Not overall realism metric.'};(qa/'evaluation.json').write_text(json.dumps(report,indent=2));print(report)
out=Image.new('RGB',(3*410,len(panels)*260+24),'white');d=ImageDraw.Draw(out)
for k,t in enumerate(['Actual masked source holdout','Old physical west','Near depth-gated candidate']):d.text((k*410+5,4),t,fill='black')
for i,(label,ims) in enumerate(panels):
 for j,a in enumerate(ims):a.thumbnail((404,230));out.paste(a,(j*410+(410-a.width)//2,24+i*260+(230-a.height)//2))
 d.text((6,24+i*260+235),label,fill='black')
out.save(qa/'comparison.jpg',quality=93)
