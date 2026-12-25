"""Evaluate unchanged fixed masks at the independent reference resolution.
Render images are true physical scene framebuffer outputs. Reject any layer
with embedded pedestrian shadows even if aggregate RGB error improves."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/native-corridor-489-actual');out=[];tiles=['tile-00','tile-01'];sheet=Image.new('RGB',(3*384,4*410),'#1b2630');d=ImageDraw.Draw(sheet)
for i,t in enumerate(tiles):
 for j in range(2):
  label=f'{t}-held-{j}';q=Path('corridor-paving-487-'+t);ref=Image.open(q/(label+'-ref.png')).convert('RGB');mask=np.asarray(Image.open(q/(label+'-mask.png')).convert('L'))>127
  a=np.asarray(ref,dtype='f4')/255.;stats=[]
  for k,x in enumerate(['ref','baseline','candidate']):
   if x=='ref':im=ref
   else:
    f=p/(label+'-'+x+'.png')
    if not f.exists():continue
    im=Image.open(f).convert('RGB'); b=np.asarray(im.resize(ref.size,Image.Resampling.LANCZOS),dtype='f4')/255.;stats.append(float(np.abs(a-b)[mask].mean()))
   y=(i*2+j)*410;sheet.paste(im.resize((384,384),Image.Resampling.LANCZOS),(k*384,y+26));d.text((k*384+10,y+6),label+' | '+x,fill='white')
  if len(stats)==2:out.append({'case':label,'maskPixels':int(mask.sum()),'baselineMAE':stats[0],'candidateMAE':stats[1],'relativeImprovement':1-stats[1]/stats[0]})
sheet.save(p/'actual-comparison-private.jpg',quality=88)
r={'views':out,'complete':len(out)==4,'selected':False,'selectionReason':'Actual candidate embeds persistent pedestrian shadows from dusk panoramas; not a physically valid reflectance material even if color error improves. Retain baseline unless a future de-illumination test succeeds.'}
if out:r['meanRelativeImprovement']=1-np.mean([x['candidateMAE'] for x in out])/np.mean([x['baselineMAE'] for x in out])
(p/'evaluation.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
