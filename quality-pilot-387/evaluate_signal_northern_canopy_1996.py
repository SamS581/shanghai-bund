"""Fixed exact-camera dusk source reserve regions plus qualitative night
source angular diagnostics. No moving pedestrian comparison. Source region
masks are private and independent of candidate output."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
marks=json.loads((R/'northern-canopy-validation-regions-private.json').read_text());out={}
def rgb(p):return np.asarray(Image.open(p).convert('RGB').resize((330,248)),np.float32)/255
def lum(a):return a@np.array([.2126,.7152,.0722])
for k,polys in marks.items():
 src=rgb(R/f'nearby-night-neighbor-dusk-original-compass-ultrawide-{k}-private.jpg')
 regs={}
 for name,poly in polys.items():
  mask=Image.new('L',(330,248));ImageDraw.Draw(mask).polygon([tuple(x)for x in poly],fill=255);m=np.array(mask)>0
  if name=='architecture':m&=(lum(src)>.27)&(src[...,0]>src[...,2]-.055)
  elif name=='foliage':m&=(lum(src)<.35)&(src[...,1]>src[...,2]*.9)
  regs[name]=m
 rec={}
 for v,suf in [('prior',''),('mild','-canopy-trial'),('strict','-canopy-strict-trial')]:
  p=R/f'nearby-dusk-exact-source-{k}{suf}-private.png'
  if not p.exists():continue
  im=rgb(p);rec[v]={}
  for name,m in regs.items():
   if not m.any():continue
   x=im[m];y=src[m];rec[v][name]={'pixels':int(m.sum()),'maeRGB':float(np.mean(np.abs(x-y))),'medianLuma':float(np.median(lum(x))),'sourceMedianLuma':float(np.median(lum(y))),'darkFraction':float(np.mean(lum(x)<.20))}
 out[k]=rec
# Approximate registered nearby night illumination diagnostic only.
Q=np.load(R/'nearby-night-facade-pixels-private.npz');night={}
for k in ('0','2'):
 pix=Q[f'pixels{k}'];src=Q[f'colors{k}'];rec={}
 for v,suf in [('prior',''),('mild','-canopy-trial'),('strict','-canopy-strict-trial')]:
  p=R/f'nearby-night-optic-fit-{k}{suf}-private.png'
  if not p.exists():continue
  im=rgb(p);x=im[pix[:,1],pix[:,0]];rec[v]={'sampleCount':len(pix),'encodedLumaMedian':float(np.median(lum(x))),'lumaAbove0p20Frac':float(np.mean(lum(x)>.2)),'roughSourceMAE':float(np.mean(np.abs(x-src)))}
 night[k]=rec
res={'limits':'Dusk whole-photograph reserve positions 52/53 exact calibrated camera, fixed static upper region only. Night camera angular fit approximate, colors/exposure uncalibrated; descriptive only.','dusk':out,'night':night}
(R/'northern-canopy-reserve-evaluation-public.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
