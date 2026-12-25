"""Fixed whole-photo held-out skyline and silhouette band evaluation.
Neither reference nor its labels enter training or geometry."""
from pathlib import Path
import numpy as np,json
from PIL import Image
p=Path('quality-pilot-387');s=p/'skyline-holdouts-506';d=p/'skyline-actual-506'
views=[]
for q in json.load(open(s/'cases-private.json')):
 k=q['label'];ref=np.array(Image.open(s/(k+'.png')).convert('RGB')).astype('f4')/255;mask=np.array(Image.open(s/(k+'-mask.png')))>0;b=np.array(Image.open(s/(k+'-skyline-band.png')))>0;row={'case':k,'maskPixels':int(mask.sum())}
 for v in ['base','split','continuous','regional','landmarks','multi','upright']:
  f=d/(k+'-'+v+'.png')
  if not f.exists():continue
  a=np.asarray(Image.open(f).convert('RGB')).astype('f4')/255
  row[v]={'buildingMAE':float(np.abs(a[mask]-ref[mask]).mean()),'bandMAE':float(np.abs(a[b]-ref[b]).mean())}
 if 'base' in row:views.append(row)
report={'views':views,'limits':'Observed building pixels and fixed band only. Quality of silhouettes, stretching and parallax independently inspected.'};(d/'evaluation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
