"""Compare actual deterministic physical-mode render pairs on frozen photo masks."""
import sys,json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');tag=sys.argv[1];rows=[]
if tag=='north-day':
 d=p/'north-day-holdout-473';m=json.load(open(d/'manifest.json'));cases=[(f'day-held-{q["index"]:02d}',d/f'day-held-{q["index"]:02d}-ref.png',d/f'day-held-{q["index"]:02d}-mask.png') for q in m]
elif tag=='day-ground':
 d=p/'day-ground-holdouts-470';m=Path('day-plaza-data-304/day-ground-qa-304');cases=[(q['label'],m/(q['label']+'-reference.png'),m/(q['label']+'-ground-mask.png')) for q in json.load(open(m/'cases.json'))[:4]]
else:raise ValueError(tag)
W=512;H=384 if tag=='north-day' else 512;grid=Image.new('RGB',(W*3,(H+28)*len(cases)),(20,22,28));dr=ImageDraw.Draw(grid)
for i,(key,r,m) in enumerate(cases):
 b=d/'baseline'/(key+'.png');c=d/'candidate'/(key+'.png')
 if not all(q.exists() for q in (r,m,b,c)):continue
 imgs=[Image.open(q).convert('RGB').resize((W,H)) for q in (r,b,c)];a,b0,c0=[np.asarray(x,dtype='f4')/255. for x in imgs];mask=np.asarray(Image.open(m).convert('L').resize((W,H),Image.Resampling.NEAREST))>127
 e0=float(np.abs(a-b0)[mask].mean());e1=float(np.abs(a-c0)[mask].mean());rows.append({'case':key,'fixedMaskPixels':int(mask.sum()),'baselineRGBMAE':e0,'candidateRGBMAE':e1,'relativeReduction':(e0-e1)/e0})
 for j,im in enumerate(imgs):grid.paste(im,(W*j,(H+28)*i+28));dr.text((W*j+10,(H+28)*i+7),['Independent reference','Before','Candidate'][j],fill='white')
assert rows;grid.save(d/'comparison-private.jpg',quality=90);(d/'evaluation.json').write_text(json.dumps({'completedPairs':len(rows),'results':rows,'limits':'Actual physical render pairs; fixed independent masks. Partial run if less than planned count.'},indent=2));print(rows)
