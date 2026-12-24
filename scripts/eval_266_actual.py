"""Evaluate held-out actual WebGL images, no tuning on holdout pixels."""
import argparse, json, zipfile, io
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
P=argparse.ArgumentParser();P.add_argument('zip',type=Path);P.add_argument('out',type=Path);a=P.parse_args();a.out.mkdir(exist_ok=True,parents=True)
z=zipfile.ZipFile(a.zip)
z2=zipfile.ZipFile('restore/qa266/Bund-QA266-Actual.zip')
old=zipfile.ZipFile('restore/qa255/Bund-QA255-Longitudinal-Actual.zip')
def image(src):
 if isinstance(src,tuple): f=io.BytesIO(src[0].read(src[1]))
 else:f=src
 return Image.open(f).convert('RGB').resize((512,512),Image.Resampling.LANCZOS)
def mask(f):return np.asarray(Image.open(f).convert('L').resize((512,512),Image.Resampling.NEAREST))>128
def err(ref,pred,region):
 return float(np.abs(np.asarray(ref,dtype=np.float32)/255-np.asarray(pred,dtype=np.float32)/255)[region].mean())
def frame(folder,name):
 return image((z,folder+'/'+name+'.png'))
def report(folder):
 return json.loads(z.read(folder+'/report.json'))
def aggregate(rows):
 cols=[k for k in rows[0] if k not in ['id','provenance','region','pixels']]
 return {k:float(np.mean([r[k] for r in rows])) for k in cols}
def grid(rows,title,path):
 w=384;h=384;top=39;out=Image.new('RGB',(w*len(rows[0][1]),top+len(rows)*(h+26)),(13,16,22));d=ImageDraw.Draw(out);d.text((10,12),title,fill='white')
 for i,(lab,ims) in enumerate(rows):
  for j,(caption,im) in enumerate(ims):
   x=j*w;y=top+i*(h+26);out.paste(im.resize((w,h),Image.Resampling.LANCZOS),(x,y));d.text((x+8,y+h+3),lab+' • '+caption,fill='white')
 out.save(a.out/path,quality=90)
all_results={}
if 'granite-results/report.json' in z.namelist():
 f='granite-results';r=report(f);cases=[c for c in json.load(open('water-walkway-260-qa/water-walkway-cases.json')) if c['kind']=='pavement'];rows=[];vis=[]
 for c in cases:
  i=c['id'];root=Path('water-walkway-260-qa');ref=image(root/(i+'-ref.jpg'));m=mask(root/(i+'-mask.png'));base=frame(f,i+'-prior-dusk');cand=frame(f,i+'-grain-dusk');rows.append({'id':i,'pixels':int(m.sum()),'prior':err(ref,base,m),'grain':err(ref,cand,m)})
  if len(vis)<3:vis.append((str(len(vis)+1),[('reference',ref),('prior',base),('actual granite grain',cand)]))
 all_results['granite']={'mean':aggregate(rows),'rows':rows,'errors':len(r['errors']),'network':len(r['network']),'renders':len(r['results'])};grid(vis,'Held-out paving • actual browser views','granite-comparison.jpg')
if 'mesh-results/report.json' in z.namelist() or 'bank-results/report.json' in z.namelist():
 cases=json.load(open('bank-qa-262/bank-cases.json'));rows=[];vis=[]
 for c in cases:
  i=c['id'];ref=image(Path('longitudinal-qa-252')/(i+'-reference.jpg'));base=image((old,'dusk-results/'+i+'-heldout-baseline.png'));upper=image((old,'dusk-results/'+i+'-heldout-trained.png'));imgs={'baseline':base,'upper':upper}
  if 'mesh-results/report.json' in z.namelist():
   for tag in ['mesh','hybrid']:imgs[tag]=frame('mesh-results',i+'-heldout-'+tag+'-dusk')
  if 'bank-results/report.json' in z.namelist():
   for tag in ['upper','seed','trained']:imgs['bank_'+tag]=frame('bank-results',i+'-heldout-'+tag+'-dusk')
  for tag in ['mesh266','combined266']:imgs[tag]=image((z2,'results/'+i+'-heldout-'+tag+'-dusk.png'))
  for region in ['lower','upper','sky']:
   m=mask(Path('bank-qa-262')/(i+'-'+region+'-mask.png'));rows.append({'id':i,'region':region,'pixels':int(m.sum()),**{k:err(ref,v,m) for k,v in imgs.items()}})
  if len(vis)<4 and (len(vis)==0 or c['heading'] != cases[0]['heading'] or len(vis)<2):vis.append((str(len(vis)+1),[('reference',ref),*[(k,v) for k,v in imgs.items() if k in ['baseline','mesh','bank_trained','mesh266','combined266']]]))
 all_results['longitudinal']={'meanByRegion':{v:aggregate([r for r in rows if r['region']==v]) for v in ['lower','upper','sky']},'rows':rows,'qa':{f:{'errors':len(report(f)['errors']),'network':len(report(f)['network']),'renders':len(report(f)['results'])} for f in ['mesh-results','bank-results'] if f+'/report.json' in z.namelist()}};grid(vis,'Independent north/south views • actual browser renders','longitudinal-comparison.jpg')
if 'day-results/report.json' in z.namelist():
 f='day-results';r=report(f);cases=json.load(open('day-field-qa-251/day-field-cases.json'));rows=[];vis=[]
 for c in cases:
  i=c['id'];root=Path('day-field-qa-251');ref=image(root/(i+'-ref.jpg'));m=mask(root/(i+'-mask.png'));base=frame(f,i+'-integrated-baseline');cand=frame(f,i+'-integrated-candidate');rows.append({'id':i,'provenance':c['provenance'],'pixels':int(m.sum()),'baseline':err(ref,base,m),'candidate':err(ref,cand,m)})
  if c['provenance']=='public':vis.append((str(len(vis)+1),[('reference',ref),('prior day',base),('actual day surface',cand)]))
 all_results['day']={'publicMean':aggregate([r for r in rows if r['provenance']=='public']),'ownerMean':aggregate([r for r in rows if r['provenance']!='public']),'publicRows':[r for r in rows if r['provenance']=='public'],'errors':len(r['errors']),'network':len(r['network']),'renders':len(r['results'])};grid(vis,'Actual day skyline • independent public captures','day-comparison.jpg')
json.dump(all_results,open(a.out/'report.json','w'),indent=2)
print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk not in ['rows','publicRows']} for k,v in all_results.items()},indent=2))
