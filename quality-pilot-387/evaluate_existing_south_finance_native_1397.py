"""Actual reserve fixed finance/Bund tower regions, baseline vs source
projector candidate; one translated walking scene. No fitting to reference."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348/native-towers-1363');d=p/'actual-1397';rows=[];proof=Image.new('RGB',(1500,1170),'#222');dr=ImageDraw.Draw(proof)
for i,k in enumerate(('held-02','walk-south','walk-further-south')):
 ims=[Image.open(d/(k+'-'+v+'-oidn.png')).convert('RGB') for v in ('base','native')];A=[np.asarray(im,'f4')/255 for im in ims];r={'case':k,'actual':True}
 if i==0:
  ref=Image.open(p/'south-held-02-ref-private.png').convert('RGB');R=np.asarray(ref,'f4')/255;assert R.shape==A[0].shape
  for n in ('finance','bund'):
   mask=np.asarray(Image.open(p/('south-held-02-'+n+'-mask.png')).convert('L'))>0;a,b=[float(abs(v[mask]-R[mask]).mean()) for v in A];r[n]={'pixels':int(mask.sum()),'baseMAE':a,'candidateMAE':b,'relativeImprovementPct':100*(1-b/max(a,1e-8))}
  ims=[ref]+ims;labels=['independent photo','prior physical','existing spire native day']
 else:r['meanRGBChange']=float(abs(A[0]-A[1]).mean());labels=['prior physical','existing spire native day']
 for j,im in enumerate(ims):im.thumbnail((500,375));proof.paste(im,(j*500,i*390));dr.text((j*500+5,i*390+377),k+' '+labels[j],fill='white')
 rows.append(r);print(r,flush=True)
proof.save(d/'comparison-1397-private.jpg',quality=94);(d/'evaluation-1397-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual comparison, one geometrically registered whole photo appearance reserve and two novel walking views. Static tower masks only; other surroundings still estimated.'},indent=2))
