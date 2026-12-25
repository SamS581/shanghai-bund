import json,numpy as np
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');d=p/'hsbc-front-646';r=json.load(open(d/'portico-fit-647-private.json'))
samples=[]
for z,rows in r['observations'].items():
 A=np.array(Image.open(d/f'view-{z}.jpg').convert('RGB'),dtype='f4')/255.
 for k,(t,b) in rows.items():
  if b is None:continue
  for q in np.linspace(.25,.75,7):
   x,y=np.rint((1-q)*np.array(t)+q*np.array(b)).astype(int);a=A[y-3:y+4,x-3:x+4].reshape(-1,3);samples.extend(a.tolist())
a=np.array(samples);L=a@np.array([.2126,.7152,.0722]);good=(L>np.percentile(L,30))&(L<np.percentile(L,80));median=np.median(a[good],axis=0)

(d/'portico-stone-calibration-650-private.json').write_text(json.dumps({'trainingStoneSRGBMedian':median.tolist(),'limits':'Actual native training shaft samples, approximate median stone radiance; not measured reflectance.'},indent=2));print(median)
