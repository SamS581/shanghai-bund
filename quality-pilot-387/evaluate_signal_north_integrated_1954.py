"""Actual integrated tower and angular water tests; compare source-defined ROIs and
same pretrial render baselines. No tuning on reserve views."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-integrated-1953';T=J/'signal-north-construction-1951';W=J/'signal-north-water-1951';A=J/'signal-reintegrated-context-1941';C=J/'signal-north-canopy-render-1947'
def im(p):return np.asarray(Image.open(p).convert('RGB'),float)/255
def mae(a,b):return float(np.abs(a-b).mean())
src57=im(A/'north-context-reserve57-private.png');src45=im(W/'water-reserve-45-private.png');new57=im(O/'source57-integrated.png');new45=im(O/'source45-integrated.png')
m=Image.new('L',(840,600));ImageDraw.Draw(m).polygon([(int(x*2),int(y*2)) for x,y in [(291,163),(412,164),(416,241),(329,204),(291,190)]],fill=255);mask=np.asarray(m)>0
a=mae(src57[mask],im(C/'source57-candidate.png')[mask]);b=mae(src57[mask],new57[mask]);v=[{'row':57,'priorMAE':a,'integratedMAE':b,'improvementPct':100*(a-b)/a}]
for i,box,k,new in [(62,(642,328,818,430),60,im(O/'source62-water-crop.png')),(45,(70,330,620,440),80,new45[330:440,70:620])]:
 x0,y0,x1,y1=box;photo=im(W/f'water-reserve-{i}-private.png')[y0:y1,x0:x1][:k];old=im(W/f'water-extra-{i}-prior.png')[:k];new=new[:k];assert photo.shape==old.shape==new.shape
 a=mae(photo,old);b=mae(photo,new);v.append({'row':i,'priorMAE':a,'integratedMAE':b,'improvementPct':100*(a-b)/a})
u=[]
for row,src,new,box,prior in [(57,src57,new57,(765,222,804,304),im(W/'source57-balanced-water.png')),(45,src45,new45,(47,216,83,297),im(T/'source45-baseline.png'))]:
 x0,y0,x1,y1=box;crop=lambda z:z[y0:y1,x0:x1]
 old=mae(crop(src),crop(prior));cur=mae(crop(src),crop(new));prev=mae(crop(src),crop(im(T/f'source{row}-construction.png')))
 u.append({'row':row,'emptyPriorMAE':old,'genericRoofTowerMAE':prev,'integratedMAE':cur,'improvementVsEmptyPct':100*(old-cur)/old,'improvementVsGenericRoofPct':100*(prev-cur)/prev})
out={'limits':'Actual raw local reserve full renders plus one crop. Same source-defined water common supports as prior; geometry now also includes tower, so minor secondary reflections may differ. No reserve fit; prior whole-project source use unknown.','water':v,'tower':u,'waterSelect':all(x['improvementPct']>-2.0 for x in v) and sum(x['improvementPct']>0 for x in v)>=2,'towerSelect':all(x['improvementVsEmptyPct']>0 for x in u)}
(O/'integrated-evaluation-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
