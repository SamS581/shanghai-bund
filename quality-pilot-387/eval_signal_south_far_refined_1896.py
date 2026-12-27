"""Independent source crop/skyline region comparison for distant geometry.
Regions fixed from source roof projections and broad horizon, not chosen using result."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-south-far-source-1885';O=J/'signal-south-far-refined-1896';crop=(0,130,1050,420);W,H=1050,290
rows=[];proof=Image.new('RGB',(W*3,H*3));fit=json.load(open(J/'signal-south-far-roof-fit-1887/south-far-roof-fit-public.json'))
for j,i in enumerate([64,74,82]):
 src=Image.open(A/f'{i}-source-private.png').convert('RGB').crop(crop);b=Image.open(O/f'{i}-baseline.png').convert('RGB');c=Image.open(O/f'{i}-candidate.png').convert('RGB');assert src.size==b.size==c.size
 ref=np.asarray(src,float)/255;proj=fit['reserveProjections'][str(i)];a=proj['slimTanTop'][0]-24;z=proj['wideCapApex'][0]+30;rx0=proj['rightTowerLeft'][0]-7;rx1=proj['rightTowerRight'][0]+22;ry=min(proj['rightTowerLeft'][1],proj['rightTowerRight'][1])-8
 X,Y=np.meshgrid(np.arange(W),np.arange(H)+crop[1]);m={'whole':np.ones((H,W),bool),'centralFarSkyline':(X>=a)&(X<=z)&(Y>=260)&(Y<=398),'rightTower':(X>=rx0)&(X<=rx1)&(Y>=ry)&(Y<=383)}
 row={'row':i,'variants':{}}
 for k,im in [('baseline',b),('candidate',c)]:
  er=abs(np.asarray(im,float)/255-ref).mean(2);row['variants'][k]={lab:float(er[v].mean())for lab,v in m.items()}
 rows.append(row)
 for k,img in enumerate([src,b,c]):proof.paste(img,(k*W,j*H))
proof.thumbnail((1800,800));proof.save('/tmp/cp920-far-refined-comparison.jpg',quality=90);(O/'south-far-eval-public.json').write_text(json.dumps({'limits':'Fixed broad source-projected skyline regions; includes sky and possible nearer occlusion. Does not establish exact geometry.','rows':rows},indent=2))
for q in rows:print(q['row'],{k:round(100*(1-q['variants']['candidate'][k]/v),2)for k,v in q['variants']['baseline'].items()})
