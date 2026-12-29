"""Fit apparent dusk water reflection bands using source-only color/bearing
observations. The emitter positions and optical band widths are visual
inferences, not exact fixtures or water dynamics. No holdout fits."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=json.load(open(R/'original-corridor-sixth-east-train-cameras-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
out=[]
for kind in ('pink','blue'):
 obs=[];pixels=[]
 for q in C:
  i=q['row'];assert q['part']=='train';im=np.asarray(Image.open(R/f'original-corridor-sixth-east-{i}-train-source-private.jpg').convert('RGB'),float)/255;I=im[215:295]
  m=((I[:,:,0]-I[:,:,1]>.19)&(I[:,:,2]-I[:,:,1]>.035)) if kind=='pink' else ((I[:,:,2]-I[:,:,0]>.16)&(I[:,:,1]-I[:,:,0]>.08));hist=gaussian_filter1d(m.sum(0).astype(float),3);j=int(hist.argmax());x,y=np.meshgrid(np.arange(900),np.arange(215,295));m&=abs(x-j)<70
  if m.sum()<500:continue
  # Center of the corroborated coherent color column, not arbitrary bright pixels.
  cx=float(np.median(x[m]));cy=float(np.median(y[m]));ray=B@np.asarray(q['cameraFrame']).T@np.r_[(np.array([cx,cy])-q['principal'])/q['focalPx'],1.];ray=ray[:2]/np.linalg.norm(ray[:2]);origin=(B@np.asarray(q['cameraLocalM']))[:2]
  spread=float(np.quantile(abs(x[m]-cx),.75)/q['focalPx']);pixels.append(I[m]);obs.append(dict(row=i,origin=origin.tolist(),ray=ray.tolist(),centerPx=[cx,cy],quantileAngularSpreadRad=spread,count=int(m.sum())))
 def fit(obs):
  a=np.array([v['origin']for v in obs]);d=np.array([v['ray']for v in obs]);n=np.stack([-d[:,1],d[:,0]],-1);p=np.linalg.lstsq(n,np.sum(n*a,axis=1),rcond=None)[0]
  def fun(p):
   w=p-a;w/=np.linalg.norm(w,axis=1,keepdims=True).clip(1e-6);return np.arctan2(np.sum(n*w,axis=1),np.sum(d*w,axis=1))
  p=least_squares(fun,p,loss='soft_l1',f_scale=.015).x;return p,fun(p)
 p,e=fit(obs);loo=[]
 for k,o in enumerate(obs):
  a,_=fit(obs[:k]+obs[k+1:]);d=np.asarray(o['ray']);w=a-o['origin'];w/=np.linalg.norm(w);loo.append(abs(np.arctan2(d[0]*w[1]-d[1]*w[0],d@w)))
 d=np.linalg.norm(np.array([o['origin']for o in obs])-p,axis=1);rec=dict(kind=kind,apparentEmitterXY=p.tolist(),trainingViews=len(obs),samples=int(sum(o['count']for o in obs)),medianAngularErrorDeg=float(np.degrees(np.median(abs(e)))),leaveOneMedianDeg=float(np.degrees(np.median(loo))),leaveOneMaxDeg=float(np.degrees(max(loo))),medianDistanceM=float(np.median(d)),bandSpreadRad=float(np.median([o['quantileAngularSpreadRad']for o in obs])),medianSourceRGB=np.median(np.concatenate(pixels),axis=0).tolist(),limits='Source-only apparent bearing and image colors. Broad water-only view-dependent optical approximation, not physical lamp geometry or measured BRDF.')
 if 150<rec['medianDistanceM']<2000 and rec['leaveOneMedianDeg']<2 and rec['leaveOneMaxDeg']<7:out.append(rec)
 print({k:v for k,v in rec.items()if k!='apparentEmitterXY'},flush=True)
(R/'original-corridor-sixth-water-reflection-fits-private.json').write_text(json.dumps(out,indent=2));print('accepted bands',len(out))
