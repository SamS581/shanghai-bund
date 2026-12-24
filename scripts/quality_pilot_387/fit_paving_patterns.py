"""Fit continuous stripe topology from observed, multi-view training pavement atlas.
Re-express as actual-scale procedural material, replacing stretched/baked low-frequency RGB."""
import json,numpy as np
from PIL import Image
from pathlib import Path
from scipy.optimize import differential_evolution,minimize
root=Path('release382/Full-scene');out=Path('quality-pilot-387');m=json.load(open(root/'scene-manifest.json'));path=sorted([(p[2],p[0]) for p in m['splat']['routePointsM']]);rows=[]
for q in m['coherentPavement']['tiles']:
 x0,z0,x1,z1=q['boundsXZ'];im=np.asarray(Image.open(root/q['file']).convert('RGBA'))[::5,::5];Y,X=np.mgrid[:im.shape[0],:im.shape[1]];x=x0+(X*5+.5)*q['texelM'];z=z0+(Y*5+.5)*q['texelM'];c=np.interp(z,[p[0] for p in path],[p[1] for p in path]);gray=im[:,:,:3].mean(-1)/255.
 # Restrict central walkable floor, no adjacent benches/water/unknown. Strongly
 # corroborated alpha from the prior measured ground atlas; no heldout input.
 k=(im[:,:,3]>250)&(x>c-7.0)&(x<c+2.8)&(gray>.22)&(gray<.85);x=x[k];z=z[k];v=gray[k];g=v-np.median(v)
 if len(x)<1000:continue
 # Maximize dark-band first-harmonic concentration. Fit orientation and spacing
 # independently per band while keeping physical pitch in plausible range.
 x0m=x.mean();z0m=z.mean();u=x-x0m;w=z-z0m
 def objective(par):
  slope,pitch=par;ph=2*np.pi*(w-slope*u)/pitch
  return -abs(np.mean(g*np.exp(-1j*ph)))
 opt=differential_evolution(objective,[(-.7,.45),(5.5,14)],seed=5,popsize=10,maxiter=35,tol=1e-4,polish=True);slope,pitch=opt.x;phase=(z-slope*x)/pitch
 # Dark band center and width fitted from binned median brightness.
 b=np.floor((phase%1)*100).astype(int);bins=np.array([np.median(v[b==i]) if (b==i).sum()>4 else np.nan for i in range(100)])
 valid=np.isfinite(bins);bins=np.interp(np.arange(100),np.where(valid)[0],bins[valid]);smooth=sum(np.roll(bins,i) for i in [-2,-1,0,1,2])/5;mid=np.argmin(smooth);low=np.median(smooth[np.argsort(smooth)[:17]]);high=np.median(smooth[np.argsort(smooth)[35:]])
 dark=smooth<(low+high)/2;center=(mid+.5)/100;dist=np.abs(((np.arange(100)/100-center+.5)%1)-.5);wband=max(.07,min(.28,float(np.mean(dark))));pred=dist[np.minimum(b,99)]<wband/2
 vr={'tile':q['tile'],'slopeDzDx':float(slope),'pitchM':float(pitch),'phaseCenter':float(center),'bandWidthFraction':wband,'darkRGBGray':float(low),'lightRGBGray':float(high),'supportSamples':int(len(v)),'contrast':float(high-low),'objective':float(-opt.fun)}
 rows.append(vr);print(vr,flush=True)
(out/'paving-patterns.json').write_text(json.dumps({'source':'Prior multi-view training-only coherent pavement maps, explicit repeat pattern fit','tiles':rows,'limits':'Broad stripe and surface-grain approximation, not measured individual joints.'},indent=2))
