import json,zipfile,io
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
z=zipfile.ZipFile('restore/qa270/Bund-QA270-Actual.zip');r=json.loads(z.read('results/report.json'));rows=[];visual=[]
for mode,folder,casefile in [('dusk','east-qa-inputs','east-cases.json'),('day','day-field-qa-251','day-field-cases.json')]:
 for c in json.load(open(Path(folder)/casefile)):
  i=c['id'];ref=Image.open(Path(folder)/(i+'-ref.jpg')).convert('RGB').resize((512,512));m=np.asarray(Image.open(Path(folder)/(i+'-mask.png')).convert('L').resize((512,512)))>128;v=np.asarray(ref,dtype=float)/255
  items=[('reference',ref)];q={'mode':mode,'provenance':c.get('provenance','public'),'id':i,'pixels':int(m.sum())}
  for t in ['bias0','bias35','bias85']:
   img=Image.open(io.BytesIO(z.read(f'results/{i}-{t}-{mode}.png'))).convert('RGB');a=np.asarray(img,dtype=float)/255;q[t]=float(np.abs(a-v)[m].mean());items.append((t,img))
  rows.append(q)
  if c.get('provenance')!='owner' and len([v for v in visual if v[0]==mode])<3:visual.append((mode,items))
agg={mode:{t:float(np.mean([q[t] for q in rows if q['mode']==mode and q['provenance']!='owner'])) for t in ['bias0','bias35','bias85']} for mode in ['dusk','day']};agg['owner']={t:float(np.mean([q[t] for q in rows if q['provenance']=='owner'])) for t in ['bias0','bias35','bias85']}
out={'publicMetrics':{k:v for k,v in agg.items() if k!='owner'},'ownerAggregate':agg['owner'],'publicRows':[q for q in rows if q['provenance']!='owner'],'errors':len(r['errors']),'network':len(r['network']),'renders':len(r['results'])}
json.dump(out,open('east-priority-270-eval.json','w'),indent=2);print(json.dumps(agg,indent=2))
w=320;h=320;img=Image.new('RGB',(4*w,32+len(visual)*(h+23)),(15,18,24));d=ImageDraw.Draw(img);d.text((10,10),'Dusk and daytime | actual browser depth-priority comparisons',fill='white')
for j,(mode,items) in enumerate(visual):
 for k,(tag,v) in enumerate(items):
  img.paste(v.resize((w,h),Image.Resampling.LANCZOS),(k*w,32+j*(h+23)));d.text((k*w+8,32+j*(h+23)+h+4),mode+' '+tag,fill='white')
img.save('east-priority-270-comparison.jpg',quality=90)
