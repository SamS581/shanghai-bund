from PIL import Image, ImageDraw
import json,sys
import numpy as np
from pathlib import Path
case=sys.argv[1];bench=case=='bench'
if bench:
 src=Path('bench-heldout-384');out=Path('bench-browser-384');refmask=[('west-bench-held','west-bench-held')]
else:
 src=Path('corridor-paving-376-'+case);out=Path('corridor-browser-378-'+case);refmask=[(q['label'],q['label']) for q in json.load(open(src/'cases.json'))]
R=[];rows=[]
for label,_ in refmask:
 ref=np.array(Image.open(src/(label+'-ref.png')).convert('RGB')).astype('float32')/255
 m=np.array(Image.open(src/(label+'-mask.png')).convert('L'))>127
 sizes=(ref.shape[1],ref.shape[0]);d={'label':label,'fixedPixels':int(m.sum())};imgs=[Image.fromarray((ref*255).round().astype('uint8'))]
 for v in ('baseline','candidate'):
  p=out/(v+'-results')/(label+'.png')
  im=Image.open(p).convert('RGB');assert im.size==sizes,(im.size,sizes);imgs.append(im);a=np.array(im).astype('float32')/255;err=np.abs(a-ref);d[v]={'fixedMAE':float(err[m].mean()),'wholeMAE':float(err.mean())}
 R.append(d);rows.append(imgs)
report={'case':case,'views':R,'allFixedImproved':all(r['candidate']['fixedMAE']<r['baseline']['fixedMAE'] for r in R),'allWholeImproved':all(r['candidate']['wholeMAE']<r['baseline']['wholeMAE'] for r in R)}
(out/'actual-report.json').write_text(json.dumps(report,indent=2));print(report)
w,h=sizes; grid=Image.new('RGB',(3*2*w,len(rows)*(2*h+24)+30),'white');draw=ImageDraw.Draw(grid)
for j,t in enumerate(('Withheld reference','Previous render','Candidate render')):draw.text((2*w*j+6,6),t,fill='black')
for k,row in enumerate(rows):
 for j,im in enumerate(row):grid.paste(im.resize((2*w,2*h)),(j*2*w,30+k*(2*h+24)))
grid.save(out/'comparison.jpg',quality=90)
