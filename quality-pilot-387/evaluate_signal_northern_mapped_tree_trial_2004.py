"""Actual mapped foliage trial, frozen candidate-location comparison. Source
green pixel evidence is approximate, not a surveyed tree mask."""
import json,numpy as np
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-mapped-tree-actual-support-private.json'))['accepted'];out=[]
for i in (52,88):
 q=cs[i];p=R/f'northern-missing-skyline-{i}-mapped-trees-private.png'
 if not p.exists():continue
 src=np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg").convert('RGB').resize((900,360))).astype(float)/255
 old=np.asarray(Image.open(R/f'northern-missing-skyline-{i}-actual-private.png').convert('RGB')).astype(float)/255;new=np.asarray(Image.open(p).convert('RGB')).astype(float)/255
 Y,X=np.meshgrid(np.arange(360),np.arange(900),indexing='ij');mask=np.zeros((360,900),bool)
 for t in Q:
  x,y,z=t['ground'];h=min(t['canopyCenterHeightM'],15.0);xyz=np.array([x,z+h,-y]);v=(xyz-C[i])@np.array(q['cameraFrame']).T;uv=(np.array(q['principal'])+q['focalPx']*v[:2]/v[2])*.6;r=max(3,q['focalPx']*4/v[2]*.6)
  mask|=((X-uv[0])**2+(Y-uv[1])**2<r*r)
 if not mask.any():continue
 e=np.abs(old[mask]-src[mask]).mean();f=np.abs(new[mask]-src[mask]).mean()
 def green(a):
  rr,g,b=a[mask].T;return float(((g>rr*.82)&(g>b+.018)&(g<.38)&(g>.035)).mean())
 out.append(dict(row=i,part=q['part'],pixels=int(mask.sum()),before=float(e),after=float(f),reduction=float(1-f/e),greenSource=green(src),greenOld=green(old),greenNew=green(new)))
(R/'northern-mapped-tree-trial-metrics-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
