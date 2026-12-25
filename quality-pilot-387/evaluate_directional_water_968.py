"""Fixed eye-height actual render water diagnostic. Predefined crop uses only
water above railing and below opposite bank. Source photo ratios are separate
observational guidance; scene view is not a matching reference."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387');d=p/'water-wave-968-actual';base=p/'integrated-physical-925-actual'
# Frozen crop from baseline actual renders before any new candidate.
roi={'north-east-day':(200,345,520,358),'south-east-night':(130,344,520,370)}
def stats(im):
 a=np.asarray(im.convert('RGB'),float)/255;y=a@np.array([.2126,.7152,.0722]);hp=y-gaussian_filter(y,4)
 def ac(axis):
  ds=min(10,(hp.shape[axis]-2))
  v=[]
  for s in range(1,ds):
   x=(slice(None),slice(s,None)) if axis==1 else (slice(s,None),slice(None))
   z=(slice(None),slice(None,-s)) if axis==1 else (slice(None,-s),slice(None))
   a,b=hp[x].ravel().copy(),hp[z].ravel().copy();a-=a.mean();b-=b.mean()
   v.append(float((a*b).mean()/max(np.sqrt((a*a).mean()*(b*b).mean()),1e-8)))
  k=next((i for i,q in enumerate(v) if q<=0),len(v));return 1+sum(v[:k])
 x,z=ac(1),ac(0)
 return {'horizontalCorrLengthPx':x,'verticalCorrLengthPx':z,'directionRatio':x/z,'lumaMean':float(y.mean()),'hpStd':float(hp.std())}
rows=[];pan=Image.new('RGB',(1280,1500),'#151515');g=ImageDraw.Draw(pan)
for i,(k,box) in enumerate(roi.items()):
 a=Image.open(base/(k+'-oidn.png')).convert('RGB');b=Image.open(d/(k+'-oidn.png')).convert('RGB');assert a.size==b.size==(640,640)
 for j,(im,label) in enumerate([(a,'Selected physical water'),(b,'Directional wave candidate')]):
  x=j*640;y=i*750;pan.paste(im,(x,y+28));g.text((x+8,y+5),f'{k} | {label}',fill='white')
  crop=im.crop(box);crop=crop.resize((640,74));pan.paste(crop,(x,y+672));g.rectangle((x+box[0],y+28+box[1],x+box[2],y+28+box[3]),outline='#ffd34a',width=1)
 rows.append({'view':k,'fixedRoi':box,'baseline':stats(a.crop(box)),'candidate':stats(b.crop(box))})
pan.save(d/'wave-comparison-private.jpg',quality=95)
(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Paired same-pose actual rendered diagnostics. Direction and contrast are visual measures, not matched photo accuracy. Select only if coherent reflection and no obvious repeating artifacts.'},indent=2));print(rows)
