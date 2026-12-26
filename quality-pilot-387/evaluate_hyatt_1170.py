"""Compare actual Hyatt night from one translated position, and day with
registered public appearance holdout. Day mask is modeled twin-tower
envelope, not independent occlusion; describe limitations."""
from pathlib import Path
import numpy as np,json,math
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'hyatt-1170-actual';G=json.load(open(p/'north-context-1016/joint-bank-1091/geometry-1091-private.json'));rows=[];night='central-north-night'
def arr(f):return np.array(Image.open(f).convert('RGB'),dtype='f4')/255
def img(a):return Image.fromarray(np.clip(a*255+.5,0,255).astype('u1'))
f=d/'hyatt'/f'{night}-oidn.png';proof=Image.new('RGB',(2304,1090),'#222');D=ImageDraw.Draw(proof)
if f.is_file():
 a=arr(p/'north-night-1164-actual/whole-windows'/f'{night}-oidn.png');b=arr(f);proof.paste(img(a),(0,0));proof.paste(img(b),(768,0));D.text((5,516),'Prior whole-window scene',fill='white');D.text((773,516),'Corrected Hyatt podium and twin towers',fill='white');rows.append({'case':night,'matchedReference':False,'wholeFrameMeanRGBChange':float(np.abs(a-b).mean())})
f=d/'hyatt/held-0-oidn.png'
if f.is_file():
 a=arr(p/'joint-day-1139-actual/corrected/held-0-oidn.png');b=arr(f);H,W=a.shape[:2];ref=arr(p/'north-day-holdout-473/day-held-00-ref.png') if False else np.asarray(Image.open(p/'north-day-holdout-473/day-held-00-ref.png').convert('RGB').resize((W,H)),dtype='f4')/255
 m=np.asarray(Image.open(p/'north-day-holdout-473/day-held-00-mask.png').convert('L').resize((W,H),Image.Resampling.NEAREST))>0
 rows.append({'case':'held-0','matchedRegisteredPublicAppearanceReserve':True,'fixedNorthSkylineMaskPixels':int(m.sum()),'baseMaskedMAE':float(np.abs(a-ref)[m].mean()),'candidateMaskedMAE':float(np.abs(b-ref)[m].mean()),'wholeFrameChange':float(np.abs(a-b).mean())})
 for i,(im,label) in enumerate(((ref,'Independent public day source'),(a,'Earlier corrected geometry'),(b,'New physical Hyatt materials'))):
  proof.paste(img(im).resize((768,512)),(i*768,540));D.text((i*768+5,1055),label,fill='white')
proof.save(d/'comparison-1170-private.jpg',quality=94);rep={'rows':rows,'limits':'Night is source-independent virtual walking position with no matched night photograph. Day public source colors excluded from training; registered camera and broader fixed north skyline mask; no claim of exact Hyatt photometry.'};(d/'evaluation-1170-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
