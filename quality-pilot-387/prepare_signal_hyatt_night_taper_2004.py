"""Preserve all source-observed facade pixels byte-identically. Smoothly
taper a bounded vertical edge light below the last supported texel to avoid
an artificial bright rectangular cliff. Inferred continuation explicitly
masked and does not change existing facade geometry."""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import gaussian_filter1d
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'hyatt-night-facade-appearance-private.json'));out=[]
for d in D:
 tex=np.asarray(Image.open(R/d['file']).convert('RGB')).astype(float)/255;mask=np.asarray(Image.open(R/d['observedMask']).convert('L'))>127
 H,W=mask.shape;im=tex.copy();infer=np.zeros((H,W),bool)
 # Only actual supported wall columns. Extend downwards up to 18% of
 # height using lower observed appearance, not roof strip or rear facet.
 for x in range(W):
  ys=np.flatnonzero(mask[:,x])
  if len(ys)<12:continue
  y0=ys[-1];col=np.median(tex[ys[-min(8,len(ys)):],x],axis=0);n=min(int(.18*H),H-1-y0)
  for dy in range(1,n+1):
   y=y0+dy
   if mask[y,x]:continue
   w=(1-dy/(n+1))**1.65
   im[y,x]=tex[y,x]*(1-w)+col*w
   infer[y,x]=True
 # Feather inferred edge only, preserving observed colors and dark
 # unobserved back wall. Source support remains distinct.
 rgb=np.uint8(np.clip(np.round(im*255),0,255));old=np.uint8(np.round(tex*255));assert np.array_equal(rgb[mask],old[mask])
 f=f"hyatt-night-tower-{d['tower']}-taper-private.png";Image.fromarray(rgb).save(R/f)
 q={**d,'taperFile':f,'inferredTaperTexels':int(infer.sum()),'inferredMaxHeightFraction':.18}
 out.append(q);print(q,flush=True)
(R/'hyatt-night-taper-appearance-private.json').write_text(json.dumps(out,indent=2))
