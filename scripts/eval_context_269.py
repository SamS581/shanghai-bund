import json,zipfile,io
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
z=zipfile.ZipFile('restore/qa269/Bund-QA269-Actual.zip')
cases=json.load(open('longitudinal-qa-252/longitudinal-cases.json'));r=json.loads(z.read('results/report.json'));out=[]
def im(id,tag):return Image.open(io.BytesIO(z.read('results/'+id+'-heldout-'+tag+'-dusk.png'))).convert('RGB')
for c in cases:
 i=c['id'];ref=Image.open(Path('longitudinal-qa-252')/(i+'-reference.jpg')).convert('RGB');a=np.asarray(im(i,'baseline'),dtype=float)/255;b=np.asarray(im(i,'context'),dtype=float)/255;v=np.asarray(ref,dtype=float)/255
 for reg in ['endpoint','static']:
  m=np.asarray(Image.open(Path('context-qa-269')/(i+'-'+reg+'.png')))>128
  if m.sum()<100:continue
  out.append({'id':i,'region':reg,'pixels':int(m.sum()),'baseline':float(np.abs(v-a)[m].mean()),'context':float(np.abs(v-b)[m].mean())})
res={'regionMean':{reg:{k:float(np.mean([q[k] for q in out if q['region']==reg])) for k in ['baseline','context']} for reg in ['endpoint','static']},'rows':out,'errors':len(r['errors']),'network':len(r['network']),'actualRenders':len(r['results'])}
print(json.dumps(res['regionMean'],indent=2));json.dump(res,open('context-269-eval.json','w'),indent=2)
chosen=[c['id'] for c in cases if c['id'] in ['2325584874649345-180','29712271535075107-0','29988865140803532-180','1777575847706792-0']]
w=384;h=384;P=Image.new('RGB',(3*w,34+(h+24)*len(chosen)),(15,18,25));d=ImageDraw.Draw(P);d.text((12,10),'Endpoint context test | fixed independent photographs and actual browser renders',fill='white')
for j,i in enumerate(chosen):
 for k,(tag,f) in enumerate([('reference',Image.open(Path('longitudinal-qa-252')/(i+'-reference.jpg')).convert('RGB')),('before',im(i,'baseline')),('OSM context',im(i,'context'))]):
  P.paste(f.resize((w,h),Image.Resampling.LANCZOS),(k*w,34+j*(h+24)));d.text((k*w+8,34+j*(h+24)+h+4),tag,fill='white')
P.save('context-269-actual-comparison.jpg',quality=92)
