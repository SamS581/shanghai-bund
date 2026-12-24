import json,zipfile,io
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
z=zipfile.ZipFile('restore/qa280/Bund-QA280-Actual.zip');b=zipfile.ZipFile('restore/qa275/Bund-QA275-Actual.zip');r=json.loads(z.read('results/report.json'));cases=json.load(open('west-qa-inputs/west-cases.json'))+[q for q in json.load(open('longitudinal-qa-252/longitudinal-cases.json')) if q['id'] in ['1777575847706792-0','29988865140803532-180','2325584874649345-180','29712271535075107-0']]
def img(z,tag,i):return Image.open(io.BytesIO(z.read('results/'+i+'-heldout-'+tag+'-dusk.png'))).convert('RGB')
rows=[];visual=[]
for c in cases:
 i=c['id'];ref=Image.open(Path('longitudinal-qa-252' if '-' in i else 'west-qa-inputs')/(i+('-reference.jpg' if '-' in i else '-ref.jpg'))).convert('RGB');v=np.asarray(ref,dtype=float)/255
 ims={'baseline':img(b,'baseline',i),'plain':img(b,'foliage',i),'bias12':img(z,'backing12',i),'bias25':img(z,'backing25',i)}
 for reg in ['foliage','sky','static']:
  m=np.asarray(Image.open(Path('foliage-qa-275')/(i+'-'+reg+'.png')))>128
  if m.sum()<100:continue
  rows.append({'id':i,'region':reg,'pixels':int(m.sum()),**{k:float(np.abs(v-np.asarray(a,dtype=float)/255)[m].mean()) for k,a in ims.items()}})
 if len(visual)<4 or '-' in i:visual.append((ref,*ims.values()))
agg={reg:{k:float(np.mean([q[k] for q in rows if q['region']==reg])) for k in ims} for reg in ['foliage','sky','static']};print(agg);json.dump({'aggregate':agg,'rows':rows,'actualRenders':len(r['results']),'errors':len(r['errors']),'network':len(r['network'])},open('foliage-backing-280-eval.json','w'),indent=2)
w=256;h=256;out=Image.new('RGB',(5*w,32+len(visual)*(h+24)),(16,18,24));d=ImageDraw.Draw(out);d.text((10,10),'Actual held-out foliage backing depth comparison',fill='white')
for j,items in enumerate(visual):
 for k,(tag,v) in enumerate(zip(['reference','prior','backing','bias12','bias25'],items)):
  out.paste(v.resize((w,h),Image.Resampling.LANCZOS),(k*w,32+j*(h+24)));d.text((k*w+8,32+j*(h+24)+h+4),tag,fill='white')
out.save('foliage-backing-280-comparison.jpg',quality=90)
