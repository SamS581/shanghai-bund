"""Actual matched contemporary source camera, not held-out photo metric.
Evaluate fixed visibility-supported and broader facade regions."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=R/'heritage-night-public-references'
def im(f):return np.array(Image.open(f).convert('RGB').resize((1100,480)),np.float32)/255
source=im(P/'bund-2026-dvtor8303.jpg');before=im(R/'heritage-contemporary-integrated-actual-private.png')
m=np.load(P/'heritage-2026-facades-masks-private.npz');regions={k:mask>0 for k,mask in m.items()};H,W=source.shape[:2];y,x=np.mgrid[:H,:W];regions['hsbcBroad']=(x>=115)&(x<=255)&(y>=269)&(y<=330);regions['customsBroad']=(x>=265)&(x<=337)&(y>=240)&(y<=328)
out={}
for variant in ('facades','facades-balanced'):
 p=R/f'heritage-facades-{variant}-actual-private.png'
 if not p.exists():continue
 after=im(p);out[variant]={}
 for k,mask in regions.items():out[variant][k]={'pixels':int(mask.sum()),'priorMAE':float(np.abs(before-source)[mask].mean()),'candidateMAE':float(np.abs(after-source)[mask].mean())}
print(json.dumps(out,indent=2));(R/'heritage-2026-facades-comparison-private.json').write_text(json.dumps(out,indent=2))
