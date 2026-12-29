"""Fixed-mask evaluation of same-camera actual raw eastward water A/B.
The source hue thresholds were fitted on training-only regions. Reserve
images only define evaluation masks, never feed the candidate shader."""
import json,numpy as np,sys
from PIL import Image,ImageDraw
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');rows=[int(x)for x in sys.argv[1:]] or [158,164];C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-east-holdout-cameras-private.json'))};out=[];sheet=Image.new('RGB',(1350,250*len(rows)),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate(rows):
 assert C[i]['part']=='holdout';ims=[Image.open(R/f'original-corridor-sixth-east-{i}-holdout-source-private.jpg').convert('RGB')]+[Image.open(R/f'original-corridor-sixth-east-dusk-holdout-{i}-{v}-native-actual-private.png').convert('RGB')for v in ('prior','reflection')];assert all(im.size==(900,450)for im in ims);c,a,b=[np.asarray(z,float)/255 for z in ims];yy,xx=np.indices(c.shape[:2]);water=(yy>=215)&(yy<295);pink=water&(c[:,:,0]-c[:,:,1]>.19)&(c[:,:,2]-c[:,:,1]>.035);blue=water&(c[:,:,2]-c[:,:,0]>.16)&(c[:,:,1]-c[:,:,0]>.08);neutral=water&~pink&~blue
 rec={'row':i}
 for key,m in [('fixedWaterBandROI',water),('fixedPink',pink),('fixedBlue',blue),('fixedNeutral',neutral)]:
  if m.sum()<100:continue
  e0=float(np.mean(abs(a[m]-c[m])));e1=float(np.mean(abs(b[m]-c[m])));rec[key]=dict(pixels=int(m.sum()),priorError=e0,newError=e1,reduction=1-e1/e0)
 out.append(rec)
 for k,(im,label)in enumerate(zip(ims,['Independent source','Prior physical raw','Source-fit reflection raw'])):sheet.paste(im.resize((450,225)),(k*450,j*250+22));draw.text((k*450+5,j*250+4),f'{i} {label}',fill='white')
sheet.save(R/'original-corridor-sixth-east-water-reflection-actual-comparison-private.jpg',quality=94);(R/'original-corridor-sixth-east-water-reflection-actual-metrics-private.json').write_text(json.dumps(out,indent=2));print(out)
