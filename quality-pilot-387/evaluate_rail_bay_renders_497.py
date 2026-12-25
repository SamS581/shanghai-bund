"""Fixed independent visible cap neighborhoods; compare actual physical
renders of selected piers-only vs repeated bay candidate."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');src=(p/'evaluate_rail_crest_497.py').read_text();exec(compile(src.split('def residual')[0],'frozen_manual_trace','exec'))
p=Path('quality-pilot-387');d=p/'rail-holdout-493';q=p/'lamp-pier-493-actual';out=[]
for key in ['142.73-holdout','163.88-holdout','247.60-holdout']:
 ref=Image.open(d/(key+'.jpg')).convert('RGB');mask=Image.new('L',ref.size);dr=ImageDraw.Draw(mask)
 for x,y in tr[key]:dr.ellipse((x-3,y-3,x+3,y+3),fill=255)
 M=np.asarray(mask)>127;mask.save(p/'rail-bay-497-actual'/(key+'-mask.png'));a=np.asarray(ref,dtype='f4')/255.;b=[]
 for var in ['candidate','bay497']:
  f=q/var/(key+'.png')
  if not f.exists():continue
  im=np.asarray(Image.open(f).convert('RGB'),dtype='f4')/255.;b.append(float(np.abs(a-im)[M].mean()))
 if len(b)==2:out.append({'view':key,'maskPixels':int(M.sum()),'baselineMAE':b[0],'candidateMAE':b[1],'relativeImprovement':1-b[1]/b[0]})
r={'views':out,'complete':len(out)==3,'limits':'Actual render color error near fixed visible cap trace positions, photometric lighting still approximate.'}
if len(out):r['meanImprovement']=1-np.mean([v['candidateMAE'] for v in out])/np.mean([v['baselineMAE'] for v in out])
(p/'rail-bay-497-actual'/'render-evaluation.json').write_text(json.dumps(r,indent=2));print(r)
