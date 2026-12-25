"""Compare actual walking-height images on opposite sides of a source switch.
The far skyline should remain nearly stable over 0.30 m of longitudinal
movement. This tests rendered continuity, not pixel-exact ground truth."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'skyline-route-527-actual';r=p/'skyline-holdouts-506';Y,X=np.mgrid[:640,:640]
# Fixed skyline eligibility from predeclared independent reference region;
# exclude the close lamp/pole where normal near parallax is expected.
mask=(np.array(Image.open(r/'92.93-holdout-mask.png'))>0)&(Y<386)&(Y>180)&(X>40)&(X<620)&~((X>155)&(X<225))
rows=[]
from scipy.ndimage import gaussian_filter
for variant in ('route-four-water','route-virtual-water'):
 f=[d/('92.93-holdout_0_'+sign+'0.15-'+variant+'.png') for sign in ('-','')]
 if not all(x.exists() for x in f):continue
 a,b=[np.asarray(Image.open(x).convert('RGB'),dtype='f4')/255 for x in f]
 err=np.abs(gaussian_filter(a,(.65,.65,0))-gaussian_filter(b,(.65,.65,0))).mean(-1)
 rows.append({'variant':variant,'actualDistanceM':.30,'fixedSkylinePixels':int(mask.sum()),'meanAbsoluteRGBChange':float(err[mask].mean()),'medianAbsoluteRGBChange':float(np.median(err[mask])),'p95AbsoluteRGBChange':float(np.percentile(err[mask],95)),'largeChangeFraction':float((err[mask]>.07).mean())})
g=Image.new('RGB',(1280,1370),(20,23,27));dr=ImageDraw.Draw(g)
for j,variant in enumerate(('route-four-water','route-virtual-water')):
 for i,sign in enumerate(('-','')):
  f=d/('92.93-holdout_0_'+sign+'0.15-'+variant+'.png')
  if not f.exists():continue
  y=j*685;dr.text((i*640+12,y+14),('BEFORE SOURCE SWITCH | ' if i==0 else 'AFTER SOURCE SWITCH | ')+variant,fill='white');g.paste(Image.open(f).convert('RGB'),(i*640,y+35))
g.save(d/'source-boundary-comparison-private.jpg',quality=93)
rep={'actualTests':rows,'limits':'0.3m eye-height translation around nearest source switch. Fixed far skyline mask excludes a close lamp. Actual geometric parallax and path-tracing noise are part of change, so not an absolute ground truth.'}
(d/'source-boundary-536-report.json').write_text(json.dumps(rep,indent=2));print(rep)
