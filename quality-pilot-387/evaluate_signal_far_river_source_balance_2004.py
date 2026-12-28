"""Fixed source-only far river rectangles. RGB median and directional spatial
statistics, no exact matching of moving wave phase or optical claim."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');rows=[]
def stat(a):
 g=a.mean(-1);h=g-gaussian_filter(g,3)
 return dict(median=np.median(a,axis=(0,1)).tolist(),highpass=float(h.std()),gradientX=float(np.diff(g,axis=1).std()),gradientY=float(np.diff(g,axis=0).std()))
for i in [52,60,72]:
 part='training'if i==52 else 'reserve';src=np.asarray(Image.open(R/f'northern-missing-skyline-{part}{i}-private.jpg').convert('RGB').resize((900,360)).crop((650,202,850,265))).astype(float)/255;s=stat(src)
 for v in ['prior','color','anisotropic','satin','soft-satin']:
  p=R/f'northern-far-water-{i}-{v}-private.png'
  if not p.exists():continue
  a=np.asarray(Image.open(p).convert('RGB')).astype(float)/255;assert a.shape==src.shape;d=stat(a)
  rows.append(dict(row=i,part=part,variant=v,source=s,actual=d,medianRGBError=float(np.abs(np.array(s['median'])-d['median']).mean()),directionalGradientError=float(np.abs(np.array([s['gradientX'],s['gradientY']])-np.array([d['gradientX'],d['gradientY']])).mean())))
(R/'northern-far-water-actual-metrics-private.json').write_text(json.dumps(rows,indent=2))
for q in rows:print(q['row'],q['variant'],'rgb',round(q['medianRGBError'],5),'grad',round(q['directionalGradientError'],5))
