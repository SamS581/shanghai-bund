"""Compare actual WebGL frames with frozen seven whole-photo holdouts.
Translated frames are inspected separately, never compared pixel-for-pixel."""
import json, numpy as np, argparse
from pathlib import Path
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('actual',type=Path);p.add_argument('--input-root',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('integrated-eval'));a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
report={}
for side in ['west','east']:
 q=a.input_root/(side+'-qa-inputs');cases=json.load(open(q/(side+'-cases.json')));rows=[]
 for c in cases:
  id=c['id'];ref=np.asarray(Image.open(q/(id+'-ref.jpg')).convert('RGB'),float)/255;mask=np.asarray(Image.open(q/(id+'-mask.png')))>128;row={'id':id,'staticPixels':int(mask.sum())}
  for tag in ['before','after']:
   im=np.asarray(Image.open(a.actual/(id+'-'+side+'-'+tag+'.png')).convert('RGB'),float)/255;row[tag]=float(np.abs(im-ref)[mask].mean())
  rows.append(row)
 avg={k:float(np.mean([r[k] for r in rows])) for k in ['before','after']};report[side]={'rows':rows,'aggregate':avg,'improvementPercent':100*(avg['before']-avg['after'])/avg['before']}
 picks=sorted(rows,key=lambda x:x['before']-x['after'],reverse=True)[:3];W=512;canvas=Image.new('RGB',(W*3,(W+28)*len(picks)),(245,245,245));draw=ImageDraw.Draw(canvas)
 for i,r in enumerate(picks):
  id=r['id']
  for j,(lab,fp) in enumerate([('Actual withheld photo',q/(id+'-ref.jpg')),('Previous WebGL',a.actual/(id+'-'+side+'-before.png')),('Candidate WebGL',a.actual/(id+'-'+side+'-after.png'))]):
   draw.text((j*W+8,i*(W+28)+8),lab,fill='black');canvas.paste(Image.open(fp).convert('RGB').resize((W,W)),(j*W,i*(W+28)+28))
 canvas.save(a.out/f'Bund-Integrated-{side}-Comparison.jpg',quality=90)
report['limits']='Actual camera height calibrated poses, excludes dynamic and sky; appearance and geometry remain incomplete. Translated views independent visual inspection.'
json.dump(report,open(a.out/'metrics.json','w'),indent=2);print(json.dumps(report,indent=2))
