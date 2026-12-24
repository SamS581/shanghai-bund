"""Actual GPU comparison of near tile, static facade and water/sky studies.
Each mode is scored against its frozen actual source mask; all translations
are inspected separately and never compared pixel-wise to source camera."""
import argparse,json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('--qa245',type=Path);p.add_argument('--qa246',type=Path);p.add_argument('--qa248',type=Path);a=p.parse_args();report={}
def compare(key,items,tags,out):
 rows=[]
 for item in items:
  id,ref,mask,files=item
  rgb=np.asarray(Image.open(ref).convert('RGB').resize((512,512),Image.Resampling.LANCZOS),float)/255;mk=np.asarray(Image.open(mask).convert('L').resize((512,512),Image.Resampling.BOX))>250;row={'id':id,'eligiblePixels':int(mk.sum())};base=None
  for tag,fp in zip(tags,files):
   img=np.asarray(Image.open(fp).convert('RGB'),float)/255
   if base is None:base=img
   row[tag]=float(abs(img-rgb)[mk].mean());row[tag+'ChangedPixels']=int((np.max(abs(img-base),axis=-1)>.05).sum())
  rows.append(row)
 agg={t:float(np.mean([r[t] for r in rows])) for t in tags};report[key]={'rows':rows,'aggregate':agg};print(key,agg,'improved',sum(r[tags[-1]]<r[tags[0]] for r in rows),'/',len(rows),flush=True)
 # Select range (best, median, worst) to show success and defects honestly.
 order=sorted(range(len(rows)),key=lambda i:rows[i][tags[-1]]-rows[i][tags[0]]);inds=list(dict.fromkeys([order[0],order[len(order)//2],order[-1]]));can=Image.new('RGB',(512*(len(tags)+1),540*len(inds)),(245,245,245));d=ImageDraw.Draw(can)
 for k,i in enumerate(inds):
  id,ref,mask,files=items[i]
  for j,(t,f) in enumerate([('Actual withheld reference',ref)]+list(zip(tags,files))):
   d.text((j*512+8,k*540+8),t,fill='black');can.paste(Image.open(f).convert('RGB').resize((512,512)),(j*512,k*540+28))
 can.save(out,quality=91)
def offline(p):
 r=json.load(open(p/'report.json'));return {'tests':len(r['results']),'errors':r.get('errors',[]),'network':r.get('network',[])}
if a.qa245:
 path=a.qa245;cases=json.load(open('near12-qa-cases.json'));items=[]
 for c in cases:
  name=c['view']['name'];f=Path('direct-near-12/holdout/images')/name;mask=Path('direct-near-12/holdout')/(name+'-alpha.png');Image.open(f).getchannel('A').save(mask)
  items.append((name,f,mask,[path/(name+'-near-baseline.png'),path/(name+'-near-near12.png')]))
 compare('near12',items,['old','candidate'],'Bund-245-Near12-Comparison.jpg')
 q=Path('west-qa-inputs');cases=json.load(open(q/'west-cases.json'));items=[(c['id'],q/(c['id']+'-ref.jpg'),q/(c['id']+'-mask.png'),[path/(c['id']+'-west-off-baseline.png'),path/(c['id']+'-west-on-baseline.png')]) for c in cases];compare('highresHistoric',items,['off','on'],'Bund-245-Historic-Comparison.jpg');report['qa245']=offline(path)
if a.qa246:
 path=a.qa246;q=Path('west-qa-inputs');cases=json.load(open(q/'west-cases.json'));items=[(c['id'],q/(c['id']+'-ref.jpg'),q/(c['id']+'-mask.png'),[path/(c['id']+'-off.png'),path/(c['id']+'-on.png')]) for c in cases];compare('historicClip',items,['off','clip'],'Bund-246-Historic-Clip-Comparison.jpg');report['qa246']=offline(path)
if a.qa248:
 path=a.qa248;q=Path('east-qa-inputs');cases=json.load(open(q/'east-cases.json'));items=[(c['id'],q/(c['id']+'-ref.jpg'),Path('near-water-qa')/(c['id']+'-near-water-mask.png'),[path/(c['id']+'-water-before.png'),path/(c['id']+'-water-after.png')]) for c in cases];compare('nearWater',items,['prior','fitted'],'Bund-248-Water-Comparison.jpg')
 q=Path('day-sky-qa-248');cases=json.load(open('day-sky-248-cases.json'));items=[(c['id'],q/(c['id']+'-ref.jpg'),q/(c['id']+'-mask.png'),[path/(c['id']+'-sky-before.png'),path/(c['id']+'-sky-after.png')]) for c in cases];compare('overcastSky',items,['clearPrior','actualOvercast'],'Bund-248-Sky-Comparison.jpg');report['qa248']=offline(path)
json.dump(report,open('qa245-246-248-evaluation.json','w'),indent=2)
