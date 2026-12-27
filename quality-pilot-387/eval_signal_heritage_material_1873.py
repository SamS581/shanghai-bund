"""Evaluate independent, fixed-region physical heritage material trial."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-adjacent-heritage-material-1873';A=J/'signal-adjacent-heritage-source-1860';fit=json.load(open(J/'signal-adjacent-heritage-fit-1863/heritage-fit-public.json'))
crop=(240,290,725,720);W,H=485,430;rows=[]
for i in [62,69,70]:
 src=Image.open(A/f'{i}-source-private.png').convert('RGB').crop(crop);b=Image.open(O/f'{i}-baseline.png').convert('RGB');c=Image.open(O/f'{i}-candidate.png').convert('RGB');assert src.size==b.size==c.size
 x0,y0=fit['reserveProjections'][str(i)]['frontLeftCornice'];gx0,gy0=fit['reserveProjections'][str(i)]['mainGableLeft'];gx1,gy1=fit['reserveProjections'][str(i)]['mainGableRight'];ax,ay=fit['reserveProjections'][str(i)]['mainGableApex']
 masks={}
 for k,poly in {'gable':[(gx0,gy0),(ax,ay),(gx1,gy1),(gx1,gy1+49),(gx0,gy0+54)],'leftWing':[(x0,y0),(gx0,gy0+23),(gx0,650),(x0,650)]}.items():
  m=Image.new('L',(W,H));ImageDraw.Draw(m).polygon([(x-crop[0],y-crop[1])for x,y in poly],fill=255);masks[k]=np.asarray(m)>0
 masks['whole']=np.ones((H,W),bool);r=np.asarray(src,dtype=float)/255;row={'row':i,'variants':{}}
 for k,im in [('baseline',b),('candidate',c)]:
  err=np.abs(np.asarray(im,dtype=float)/255-r).mean(2);row['variants'][k]={l:float(err[m].mean())for l,m in masks.items()}
 rows.append(row)
(O/'heritage-material-eval-public.json').write_text(json.dumps({'limits':'Fixed broad gable and left-wing source proxy with possible foreground occlusion, reserved photographs not used in material fitting.','rows':rows},indent=2))
