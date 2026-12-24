import numpy as np,cv2,json
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('qa240-actual');W=512
def im(f):return np.asarray(Image.open(f).convert('RGB').resize((W,W),Image.Resampling.LANCZOS),float)/255
rows=[];cases=json.load(open('near11-qa-cases.json'))
for i,c in enumerate(cases):
 v=c['view'];f=Path('direct-near-11/holdout/images')/v['name'];rgba=np.asarray(Image.open(f).convert('RGBA').resize((W,W),Image.Resampling.LANCZOS));ref=rgba[:,:,:3]/255;mask=cv2.erode(np.uint8(rgba[:,:,3]>240),np.ones((3,3),np.uint8))>0
 b=im(p/f'before-near-{i}.png');a=im(p/f'after-near-{i}.png');rows.append({'id':c['id'],'heading':c['heading'],'i':i,'before':float(abs(b-ref)[mask].mean()),'after':float(abs(a-ref)[mask].mean())})
r=json.load(open(p/'report.json'));states=[{'tag':x['tag'],'points':x['stats']['tiles']['points'],'ids':x['stats']['tiles']['ids']} for x in r['results'] if x.get('id')=='near-0'];print(states);print(rows);agg={k:float(np.mean([v[k] for v in rows])) for k in ['before','after']};print(agg);print([x for x in r['results'] if 'movement'in x]);json.dump({'near':rows,'aggregate':agg,'binding':states,'limits':'Near 11 loaded correct asset. Fixed alpha eligible pixels. Lamp silhouette profile manually viewed; exact mass/height not surveyed.'},open('qa240-evaluation.json','w'),indent=2)
out=Image.new('RGB',(1536,1620),(240,240,240));d=ImageDraw.Draw(out)
for j,i in enumerate(sorted(range(len(rows)),key=lambda j:rows[j]['before']-rows[j]['after'],reverse=True)[:2]):
 for k,(lab,f) in enumerate([('Reference',Path('direct-near-11/holdout/images')/cases[i]['view']['name']),('Before',p/f'before-near-{i}.png'),('After',p/f'after-near-{i}.png')]):
  d.text((k*512+5,j*540+5),lab,fill='black');out.paste(Image.open(f).convert('RGB').resize((512,512)),(k*512,j*540+28))
i=0;c=json.load(open('east-qa-inputs/east-cases.json'))[i]
for k,(lab,f) in enumerate([('Reference',Path('east-qa-inputs')/(c['id']+'-ref.jpg')),('Before lamp',p/f'before-east-{i}.png'),('Photo-measured lamp',p/f'after-east-{i}.png')]):
 d.text((k*512+5,1085),lab,fill='black');out.paste(Image.open(f).convert('RGB').resize((512,512)),(k*512,1108))
out.save('Bund-240-Actual-Comparison.jpg',quality=93)
