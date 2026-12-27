"""Actual same-camera visual cell trial, source-only fixed native crop.
No reserve-dependent fitting or candidate-specific appearance mask."""
import cv2,numpy as np,json,sys
from pathlib import Path
from PIL import Image,ImageDraw
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');refined='--refined'in sys.argv
report=[];mont=[]
if refined:
 plan=json.load(open(O/'stairwell-platform-cell-refined-render-public.json'));prefix='stairwell-platform-refined'
else:
 plan=json.load(open(O/'stairwell-platform-cell-render-public.json'));prefix='stairwell-platform'
for row in [64,66,70]:
 q=next(v for v in plan['views']if v['row']==row and v['variant']=='prior');x,y,X,Y=q['crop'];a=cv2.imread(str(O/f'{prefix}{row}-prior-private.png'));b=cv2.imread(str(O/f'{prefix}{row}-cell-private.png'));H,W=a.shape[:2];r=cv2.resize(cv2.imread(str(O/f'wall-reserve{row}-private.jpg')),(900,600),interpolation=cv2.INTER_AREA)[y:y+H,x:x+W];assert a.shape==b.shape==r.shape
 e=[abs(z.astype(float)-r).mean(2)for z in [a,b]];d={'row':row,'crop':q['crop'],'nativeRasterSize':[W,H],'wholeMAE':[float(v.mean())for v in e],'changedFraction':float(np.any(a!=b,axis=2).mean())};report.append(d);print(d,flush=True)
 out=Image.new('RGB',(750,270),'white');dr=ImageDraw.Draw(out)
 for k,(u,label)in enumerate(zip([r,a,b],['Actual reserve '+str(row),'Selected prior','Rebuilt platform'])):
  p=Image.fromarray(u[:,:,::-1]);p.thumbnail((245,245));out.paste(p,(k*250+(250-p.width)//2,23));dr.text((k*250+5,4),label,fill='black')
 mont.append(out)
out=Image.new('RGB',(750,len(mont)*270),'white')
for k,m in enumerate(mont):out.paste(m,(0,k*270))
suffix='-refined'if refined else ''
out.save(O/f'stairwell-platform-cell{suffix}-comparison-private.jpg',quality=93)
(O/f'stairwell-platform-cell{suffix}-evaluation-public.json').write_text(json.dumps({'limits':'Actual source and rendered fixed crops at three novel whole-photo reserves. Geometry/texture fitted only from distinct training views.','rows':report},indent=2))
