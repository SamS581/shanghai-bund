"""Fixed independent visible-pier masks on original whole-photo holdouts.
Exclude people from the scored polygons. Actual renderer output only."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'rail-holdout-493';q=p/'lamp-pier-493-actual'
masks={'92.93-holdout':[(108,222),(149,218),(151,243),(111,247)],'142.73-holdout':[(135,216),(174,212),(175,235),(137,239)],'163.88-holdout':[(29,292),(115,274),(117,318),(35,335)],'247.60-holdout':[(70,244),(98,239),(102,268),(74,274)]}
out=[];sheet=Image.new('RGB',(3*384,5*410),'#18222c');dr=ImageDraw.Draw(sheet)
for i,(key,poly) in enumerate(masks.items()):
 ref=Image.open(d/(key+'.jpg')).convert('RGB');mask=Image.new('L',ref.size);ImageDraw.Draw(mask).polygon(poly,fill=255);M=np.asarray(mask)>127;mask.save(q/(key+'-fixed-visible-pier-mask.png'));a=np.array(ref,dtype='f4')/255.
 stats=[]
 for j,var in enumerate(('reference','baseline','candidate')):
  f=q/var/(key+'.png')
  if var=='reference':im=ref
  elif f.exists():
   im=Image.open(f).convert('RGB');b=np.asarray(im,dtype='f4')/255.;stats.append(float(np.abs(a-b)[M].mean()))
  else:continue
  x=j*384;y=i*410;sheet.paste(im,(x,y+26));dr.text((x+8,y+6),key+' | '+var,fill='white')
 if len(stats)==2:out.append({'case':key,'visiblePierPixels':int(M.sum()),'baselineMAE':stats[0],'candidateMAE':stats[1],'improvement':1-stats[1]/stats[0]})
for j,var in enumerate(('baseline','candidate')):
 f=q/var/'walk-1.5.png'
 if f.exists():sheet.paste(Image.open(f).convert('RGB'),((j+1)*384,4*410+26));dr.text(((j+1)*384+8,4*410+6),'Translated walking view | '+var,fill='white')
sheet.save(q/'actual-comparison-private.jpg',quality=90)
r={'views':out,'fullBenchmarkComplete':len(out)==len(masks),'limits':'Predeclared visible-pier face regions, no dynamic human pixels intentionally included. Actual RGB differences include illumination, not solely geometry.'}
if len(out):r['meanImprovement']=1-np.mean([x['candidateMAE'] for x in out])/np.mean([x['baselineMAE'] for x in out])
(q/'evaluation.json').write_text(json.dumps(r,indent=2));print(r)
