import json,zipfile,io
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
z=zipfile.ZipFile('restore/qa271272/Bund-QA271-272-Actual-Verified.zip');old=zipfile.ZipFile('restore/qa269/Bund-QA269-Actual.zip');cases=json.load(open('longitudinal-qa-252/longitudinal-cases.json'));rows=[];vis=[]
def img(z,f):return Image.open(io.BytesIO(z.read(f))).convert('RGB')
for c in cases:
 i=c['id'];ref=Image.open(Path('longitudinal-qa-252')/(i+'-reference.jpg')).convert('RGB');v=np.asarray(ref,dtype=float)/255
 pictures={'baseline':img(old,'results/'+i+'-heldout-baseline-dusk.png'),'context':img(old,'results/'+i+'-heldout-context-dusk.png'),'atlas':img(z,'qa271/results/'+i+'-heldout-atlas-dusk.png'),'ghost':img(z,'qa272/results/'+i+'-heldout-ghost-dusk.png')}
 for reg in ['endpoint','static']:
  m=np.asarray(Image.open(Path('context-qa-269')/(i+'-'+reg+'.png')))>128
  if m.sum()<100:continue
  rows.append({'id':i,'region':reg,'pixels':int(m.sum()),**{k:float(np.abs(v-np.asarray(p,dtype=float)/255)[m].mean()) for k,p in pictures.items()}})
 if i in ['2325584874649345-180','29712271535075107-0','29988865140803532-180','1777575847706792-0']:vis.append((i,[('reference',ref),*pictures.items()]))
agg={reg:{k:float(np.mean([q[k] for q in rows if q['region']==reg])) for k in ['baseline','context','atlas','ghost']} for reg in ['endpoint','static']};report={'regionMean':agg,'rows':rows,'qa':{}}
for n in ['qa271','qa272']:
 r=json.loads(z.read(n+'/results/report.json'));report['qa'][n]={'renders':len(r['results']),'errors':len(r['errors']),'network':len(r['network'])}
print(json.dumps(report['regionMean'],indent=2));json.dump(report,open('context-271-ghost-272-eval.json','w'),indent=2)
w=360;h=360;grid=Image.new('RGB',(w*5,32+(h+25)*len(vis)),(12,15,20));d=ImageDraw.Draw(grid);d.text((10,9),'Actual static context comparisons | independent whole-photo holdouts',fill='white')
for j,(i,pictures) in enumerate(vis):
 for k,(tag,p) in enumerate(pictures):
  grid.paste(p.resize((w,h),Image.Resampling.LANCZOS),(w*k,32+j*(h+25)));d.text((w*k+8,32+j*(h+25)+h+3),tag,fill='white')
grid.save('context-271-ghost-272-comparison.jpg',quality=92)
