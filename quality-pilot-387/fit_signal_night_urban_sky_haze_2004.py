"""Fit an angular night-sky haze model from real photographic source sky.
Use only train views; reserve held out. No image background, actual direct
sky radiance approximation, not photometric calibration or atmosphere model."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'night-reference-perspective-eye-calibrations-private.json'));D['16']=json.load(open(R/'night-reference-west-eye-pose-private.json'))
samples={};bins=np.arange(.065,.565,.025)
# Broad source masks avoid individual people, lamp bloom and horizon
# architecture. Sample sky only from top-connected smooth dark sky regions.
for i in [6,16,10]:
 q=D[str(i)];im=np.asarray(Image.open(R/f'northern-night-expanded-originals-private/night-original-{i:02}.jpg').convert('RGB').resize((1008,756),Image.Resampling.LANCZOS)).astype(float)/255
 f,k=q['parameters'][-2:];yy,xx=np.meshgrid(np.arange(756)+.5,np.arange(1008)+.5,indexing='ij');a=np.stack([(xx-504)/f,-(yy-378)/f],-1);u=a.copy()
 for _ in range(10):u=a/(1+k*np.sum(u*u,axis=-1,keepdims=True))
 ray=np.dstack([u,np.ones_like(u[...,0])])@np.array(q['frame']).T;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);e=np.arcsin(np.clip(ray[...,2],-1,1))
 sm=np.stack([gaussian_filter(im[:,:,c],2)for c in range(3)],-1);Y=im.mean(-1);g=np.hypot(*np.gradient(gaussian_filter(Y,1.3)))
 valid=(Y<.36)&(Y>.007)&(np.ptp(im,axis=-1)<.18)&(g<.009)&(np.max(abs(im-sm),axis=-1)<.035)&(yy<.48*756)&(xx>12)&(xx<996)
 # Bright lamps and building pixels near apparent horizon can be large
 # smooth regions: robust quantile trimming in each angular bin, never use
 # highest-brightness pixels to drive haze. Keep real color.
 valid&=(e>.055)&(e<.65)
 samples[i]=[]
 for z in bins:
  m=valid&(abs(e-z)<.0125);p=im[m]
  if len(p)<300:continue
  l=p.mean(-1);lo,hi=np.quantile(l,[.12,.72]);p=p[(l>=lo)&(l<=hi)]
  if len(p)<200:continue
  samples[i].append(dict(elevation=float(z),rgb=np.median(p,axis=0).tolist(),count=len(p)))
 print(i,'angular bins',len(samples[i]),'samples',sum(v['count']for v in samples[i]),flush=True)
T=[q for i in [6,16]for q in samples[i] if q['elevation']>=.14];E=np.array([q['elevation']for q in T]);Y=np.array([q['rgb']for q in T])
# Low-angle light dome falls off in elevation; high-elevation background
# near-black. Fit RGB jointly with common decay scale, robust per-view.
def model(p,x):return p[:3]+p[3:6]*np.exp(-x[...,None]/p[6])
p=least_squares(lambda p:(model(p,E)-Y).ravel(),[.025,.027,.035,.15,.15,.19,.12],bounds=([0,0,0,0,0,0,.03],[.15,.15,.15,.6,.6,.6,.7]),loss='soft_l1',f_scale=.015).x
out=dict(parameters=p.tolist(),training=[6,16],reserve=[10],samples={str(i):v for i,v in samples.items()},limits='Approximate angular encoded appearance, differing camera exposures. Robust sky-only samples; no actual photometric or scattering coefficient inference. Direct camera sky only; urban bounce unchanged.')
for i in (6,16,10):
 E0=np.array([q['elevation']for q in samples[i]]);Y0=np.array([q['rgb']for q in samples[i]]);out['fitMedianAbsoluteRGB'+str(i)]=float(np.median(abs(model(p,E0)-Y0)))
out['ramp']=[]
for elev in [0,.025,.05,.075,.10,.15,.22,.30,.40,.55,.75,np.pi/2]:
 c=np.clip(model(p,np.array(elev)),0,1);out['ramp'].append(dict(sinElevation=float(np.sin(elev)),encodedRGB=c.tolist()))
(R/'night-urban-sky-haze-fit-private.json').write_text(json.dumps(out,indent=2));print('parameters',np.round(p,4),'fit source',[(i,out['fitMedianAbsoluteRGB'+str(i)])for i in (6,16,10)],flush=True);print('ramp',[(round(q['sinElevation'],2),[round(x,3)for x in q['encodedRGB']])for q in out['ramp']])
