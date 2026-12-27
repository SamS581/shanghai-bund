"""Measure the same fixed geometry crops in earlier selected and new modes.
Source alpha denotes original available reference pixels; no appearance-dependent
masking of candidate or post-hoc pose fit."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-east-multiview-1958';report=[];montage=[]
for mode,names in [('day',['day-north-color']),('night',['owner-night-01','owner-night-03'])]:
 D=J/('signal-native-day-1696' if mode=='day' else 'signal-native-night-1695')
 for name in names:
  plan=next(q for q in json.load(open(O/f'east-two-towers-{mode}-pose-conditioned-report-public.json'))['views'] if q['name']==name);x,y,X,Y=plan['crop']
  a=np.array(Image.open(O/f'{name}-two-towers-pose-conditioned-prior-reserve-private.png').convert('RGB'));b=np.array(Image.open(O/f'{name}-two-towers-pose-conditioned-native-reserve-private.png').convert('RGB'));assert a.shape==b.shape
  h,w=a.shape[:2];r=np.array(Image.open(D/f'{name}-source-private.png').convert('RGBA'))[y:y+h,x:x+w];m=r[:,:,3]>220
  assert r.shape[:2]==a.shape[:2];r=r[:,:,:3];e=[abs(u.astype(float)-r).mean(2)for u in (a,b)]
  items=[]
  for label,bb in [('wholeCrop',plan['crop']),*plan['geometryRegions'].items()]:
   x1,y1,x2,y2=bb;x1=max(0,x1-x);y1=max(0,y1-y);x2=min(w,x2-x);y2=min(h,y2-y)
   mask=m[y1:y2,x1:x2];N=int(mask.sum());mae=[float(u[y1:y2,x1:x2][mask].mean())for u in e] if N else []
   items.append({'region':label,'availableReferencePixels':N,'MAE':mae})
  row={'mode':mode,'reserve':name,'nativeCrop':plan['crop'],'regions':items};report.append(row);print(row)
  im=Image.new('RGB',(750,230),'white');d=ImageDraw.Draw(im)
  for k,(u,label) in enumerate(zip([r,a,b],['Actual reserved source','Prior mode','Physical native towers'])):
   part=Image.fromarray(u);part.thumbnail((245,200));im.paste(part,(k*250+(250-part.width)//2,25));d.text((k*250+5,6),label,fill='black')
  montage.append(im)
p=Image.new('RGB',(750,len(montage)*230),'white')
for k,im in enumerate(montage):p.paste(im,(0,k*230))
p.save(O/'east-two-tower-mode-pose-conditioned-montage-private.jpg',quality=92)
(O/'east-two-tower-mode-pose-conditioned-evaluation-public.json').write_text(json.dumps({'limits':'Mode source target regions withheld; pose conditioned using only external Pearl sphere controls; previous fixed camera benchmark remains primary with source alpha (available reference color only). Region extents from selected geometry, fixed. Legacy registration can be imperfect. No final source appearance used for new native atlases.','rows':report},indent=2))
