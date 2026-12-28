"""Fixed camera & exposure comparisons for local architectural illumination.
Exact rendered-surface masks test intended facade and nearby pavement
spill; night photo correspondences remain approximate and uncalibrated."""
from pathlib import Path
import numpy as np,json
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'asia-club-wash-visible-pixels-private.npz');photo=np.load(R/'nearby-night-facade-pixels-private.npz')
def rgb(p):return np.asarray(Image.open(p).convert('RGB').resize((330,248)),np.float32)/255
def lum(a):return a@np.array([.2126,.7152,.0722])
exact={}
for v in ('prior','narrow','layered','upper'):
 p=R/f'nearby-night-exact-dusk-camera-0-{v}-private.png'
 if not p.exists():continue
 a=rgb(p);rec={}
 for key in ('facade','floor','foliage'):
  pix=Q[key]
  if not len(pix):continue
  x=a[pix[:,1],pix[:,0]];rec[key]={'pixels':len(x),'medianRGB':np.median(x,axis=0).tolist(),'lumaPercentiles':np.percentile(lum(x),[10,50,90]).tolist(),'brightFraction':float(np.mean(lum(x)>.30))}
 exact[v]=rec
near={}
for i in ('0','2'):
 p=photo[f'pixels{i}'];src=photo[f'colors{i}'];entry={}
 for v in ('prior','narrow','layered','upper'):
  f=R/(f'nearby-night-optic-fit-{i}-stereo-cluster-trial-private.png'if v=='prior' else f'nearby-night-optic-fit-{i}-wash-{v}-private.png')
  if not f.exists():continue
  x=rgb(f)[p[:,1],p[:,0]];entry[v]={'lumaMedian':float(np.median(lum(x))),'brightFraction':float(np.mean(lum(x)>.20)),'approximateSourceColorError':float(np.mean(np.abs(x-src)))}
 near[i]=entry
d={'limits':'Equal actual renderer camera/exposure with ray-defined facade and pavement regions. Nearby night references have uncertain exact translation/exposure; source color comparisons are descriptive only. No claim of calibrated installed luminaire photometry.','exactRender':exact,'approximateNightSource':near}
(R/'asia-club-wash-evaluation-public.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2))
