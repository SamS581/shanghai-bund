"""Deterministic geometry/albedo-guided A-trous reconstruction of a low-sample
physical Monte Carlo night render, tested with independent higher-sample
render. No generation, no photo compositing, no geometry or lighting changes."""
from pathlib import Path
import numpy as np,json
from scipy.ndimage import median_filter,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');a=np.load(R/'northern-night-guide-low-private.npz');b=np.load(R/'northern-night-guide-high-private.npz');c=np.maximum(a['radiance'].astype(np.float32),0);ref=np.maximum(b['radiance'].astype(np.float32),0);alb=np.clip(a['albedo'],0,5).astype(np.float32);nor=a['normal'].astype(np.float32);normalLen=np.linalg.norm(nor,axis=-1,keepdims=True);nor/=np.maximum(normalLen,1.e-6);depth=np.clip(a['depth'][...,0],.1,1e9).astype(np.float32);dep=np.log(depth);sky=depth>1e7;Y=np.array([.2126,.7152,.0722],np.float32);l=c@Y;rl=ref@Y;log=np.log1p(30*l);med=median_filter(log,size=3);mad=median_filter(abs(log-med),size=3);sigma=np.maximum(.07,1.4826*mad);base=c.copy();H,W=l.shape;rows=np.arange(H);cols=np.arange(W);K=np.array([1,4,6,4,1],np.float32)/16
# Strong isolated outliers in HDR within similar geometric surfaces are
# downweighted by the multiscale guide rather than painting arbitrary light.
def shift(q,dy,dx):return q[np.clip(rows+dy,0,H-1)[:,None],np.clip(cols+dx,0,W-1)[None,:]]
current=c.copy()
for step in (1,2,4):
 sums=np.zeros((H,W),np.float32);out=np.zeros_like(current);L=np.log1p(30*(current@Y));Lref=gaussian_filter(L,.7)
 for iy in range(-2,3):
  for ix in range(-2,3):
   dy,dx=iy*step,ix*step;nd=shift(nor,dy,dx);ndot=np.maximum(0,(nor*nd).sum(-1));sameSky=sky==shift(sky,dy,dx);normalWeight=np.where(sky,1.,ndot**48);dweight=np.exp(-abs(dep-shift(dep,dy,dx))/.045);da=np.linalg.norm(alb-shift(alb,dy,dx),axis=-1);aw=np.exp(-da/.15);# luminous boundaries use smoothed log radiance; adapt to local Monte Carlo noise.
   dl=abs(Lref-shift(Lref,dy,dx));lw=np.exp(-dl/np.maximum(.15,2.7*sigma));w=K[iy+2]*K[ix+2]*sameSky*normalWeight*dweight*aw*lw;w=w.astype(np.float32);out+=w[...,None]*shift(current,dy,dx);sums+=w
 current=out/np.maximum(sums[...,None],1e-8)
# Preserve sharper detail where guide uncertainty is large; blend 15% raw.
den=.85*current+.15*base
# Quantitative comparison in physical linear radiance and compressed log-luma,
# independent higher-sample render, not original photographic truth.
def metric(x):
 lum=x@Y;return {'meanAbsoluteLinearRGB':float(abs(x-ref).mean()),'linearRGBMSE':float(((x-ref)**2).mean()),'logLumaRMSE':float(np.sqrt(((np.log1p(30*lum)-np.log1p(30*rl))**2).mean())), 'logLumaGradientRMSE':float(np.sqrt(np.mean((np.diff(np.log1p(30*lum),axis=0)-np.diff(np.log1p(30*rl),axis=0))**2)))}
rep={'dimensions':[W,H],'raw':metric(c),'guided':metric(den),'limits':'Actual independent higher-sample physical renderer is only a noise-reference, not source-photo realism or exact ground truth. Geometry, shading and camera unchanged; no synthesized pixel content.'};print(rep,flush=True);(R/'night-guide-denoise-eval-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(R/'night-guide-denoised-radiance-private.npz',radiance=den)
