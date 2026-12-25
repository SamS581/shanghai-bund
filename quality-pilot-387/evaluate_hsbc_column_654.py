"""Fixed actual whole-photo holdout portico region comparison; compare
physical column reconstruction to previously validated dome/finial base.
Same two exact calibrated 512px dusk cameras. Predefined center ROI includes
surrounding architecture; no holdout fitting."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'hsbc-measured-dome-624-actual';r=p/'west-landmarks-holdout-483'
regions=[(262,255,353,378),(273,267,365,376)];rows=[];o=Image.new('RGB',(900,490),(20,20,20));dr=ImageDraw.Draw(o)
for i,(x,y,X,Y) in enumerate(regions):
 k=f'hsbc-{i}';files=[r/(k+'-ref.png'),d/'portico650'/(k+'-dusk-oidn.png'),d/'column654'/(k+'-dusk-oidn.png')];a=[np.asarray(Image.open(f).convert('RGB'),dtype='f4')/255 for f in files];M=np.asarray(Image.open(r/(k+'-mask.png')).convert('L'))>127;Q=np.zeros(M.shape,bool);Q[y:Y,x:X]=True
 for lab,mask in [('fixedPorticoROI',Q),('actualArchitectureInROI',Q&M),('wholeArchitectureMask',M)]:
  e=[float(np.abs(v[mask]-a[0][mask]).mean()) for v in a[1:]];rows.append({'case':k,'region':lab,'pixels':int(mask.sum()),'baselineRGBMAE':e[0],'candidateRGBMAE':e[1],'relativeReduction':1-e[1]/e[0]})
 for j,(f,label) in enumerate(zip(files,['actual withheld','measured portico','native shaft color'])):
  im=Image.open(f).convert('RGB').crop((x,y,X,Y));im=im.resize((im.width*2,im.height*2));im.thumbnail((290,225));o.paste(im,(j*300+(300-im.width)//2,i*245+20));dr.text((j*300+5,i*245+3),k+' '+label,fill='white')
o.save(d/'column654-heldout-comparison-private.jpg',quality=95);(d/'column654-evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual same-camera RGB comparison. Fixed portico region predetermined from reference; independent source architecture mask, illumination differences remain.'},indent=2));print(json.dumps(rows,indent=2))
