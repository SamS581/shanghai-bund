import json,zipfile,io
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
z=zipfile.ZipFile('restore/qa282/Bund-QA282-Actual.zip');cases=json.load(open('longitudinal-qa-252/longitudinal-cases.json'));rows=[];vis=[];r=json.loads(z.read('results/report.json'))
def img(z,f):return Image.open(io.BytesIO(z.read(f))).convert('RGB')
for c in cases:
 i=c['id'];ref=Image.open(Path('longitudinal-qa-252')/(i+'-reference.jpg')).convert('RGB');v=np.asarray(ref,dtype=float)/255
 pictures={tag:img(z,'results/'+i+'-heldout-'+tag+'-dusk.png') for tag in ['baseline','infill']}
 changed=(np.asarray(pictures['baseline'])!=np.asarray(pictures['infill'])).any(-1)
 for reg in ['endpoint','static']:
  m=np.asarray(Image.open(Path('context-qa-269')/(i+'-'+reg+'.png')))>128
  if m.sum()<100:continue
  rows.append({'id':i,'region':reg,'pixels':int(m.sum()),'changed':int((m&changed).sum()),**{k:float(np.abs(v-np.asarray(p,dtype=float)/255)[m].mean()) for k,p in pictures.items()}})
 if changed.sum()>50:vis.append((i,[('reference',ref),*pictures.items()]))
agg={reg:{k:float(np.mean([q[k] for q in rows if q['region']==reg])) for k in ['baseline','infill']} for reg in ['endpoint','static']};report={'regionMean':agg,'rows':rows,'qa':{'renders':len(r['results']),'errors':len(r['errors']),'network':len(r['network'])}}
print(json.dumps(report['regionMean'],indent=2));print([(q['id'],q['changed']) for q in rows if q['region']=='static']);json.dump(report,open('walkway-282-eval.json','w'),indent=2)
w=320;h=320;grid=Image.new('RGB',(w*3,32+(h+25)*max(1,len(vis))),(12,15,20));d=ImageDraw.Draw(grid);d.text((10,9),'Actual walkway infill comparisons | independent whole-photo holdouts',fill='white')
for j,(i,pictures) in enumerate(vis):
 for k,(tag,p) in enumerate(pictures):
  grid.paste(p.resize((w,h),Image.Resampling.LANCZOS),(w*k,32+j*(h+25)));d.text((w*k+8,32+j*(h+25)+h+3),tag,fill='white')
grid.save('walkway-282-comparison.jpg',quality=92)
