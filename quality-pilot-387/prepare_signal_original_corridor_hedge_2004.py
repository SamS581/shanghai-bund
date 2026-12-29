"""Fit an approximate continuous trimmed hedge frontage from corroborated
low vegetation/terrain source depth in global longitudinal coordinates.
Training-source image front-edge marks are a secondary check, not used to
overrule the supported depth clusters. Unobserved continuation is explicit."""
import json,numpy as np
from pathlib import Path
from scipy.interpolate import UnivariateSpline
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=json.load(open(R/'original-corridor-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));land=V[:,-1,:];shore=V[:,0,:];o=land[0,:2];f=land[-1,:2]-o;f/=np.linalg.norm(f);q=np.array([-f[1],f[0]]);p=land[:,:2]-o;long=p@f
data=np.load(R/'original-corridor-landward-source-points-private.npz');p=data['world'][:,:2]-o;x=p@f;y=p@q;h=data['heightFromDeckEdge'];k=data['label'];v=data['view'];results=[]
for lo in np.arange(0,long[-1]+1,4):
 m=(x>=lo)&(x<lo+4)&np.isin(k,(8,9))&(h>.45)&(h<1.6)&(y>0)&(y<13)
 bins=[]
 for z in np.arange(0,13,.4):
  t=m&(abs(y-z)<.4);n=len(np.unique(v[t]));cnt=int(t.sum())
  if n>=4 and cnt>=20:bins.append((float(z),cnt,n))
 if not bins:continue
 peak=max(bins,key=lambda z:z[1]*z[2]);results.append(dict(x=float(lo+2),peak=peak[0],points=peak[1],sourceViews=peak[2]))
# Fit smooth trend through robustly supported depth; do not allow short sparse
# outlier at final bin to pull away from observed long straight frontage.
a=np.array([r['x'] for r in results]);b=np.array([r['peak'] for r in results]);w=np.sqrt(np.minimum([r['points'] for r in results],500)/500)
fit=least_squares(lambda p:(p[0]+p[1]*a-b)*w,[4.,.06],loss='soft_l1',f_scale=.6).x
ok=abs(fit[0]+fit[1]*a-b)<1.25;assert ok.sum()>=12
sp=UnivariateSpline(a[ok],b[ok],w=w[ok],s=1.4,k=2,ext=3)
# Source low vegetation peak mostly near top/inside: front face placed 0.4m
# toward promenade, width .85m and height 1.1m approximate source profile.
# Project each row's land direction to fitted global frontage.
direction=land[:,:2]-shore[:,:2];direction/=np.linalg.norm(direction,axis=1)[:,None];front=land.copy();offsets=[]
for i in range(len(land)):
 d=direction[i];offset=0.
 for j in range(5):
  xy=land[i,:2]+d*offset;xx=(xy-o)@f;yy=(xy-o)@q;target=float(sp(xx))-.40;offset+=float((target-yy)/max(.4,d@q))
 offset=float(np.clip(offset,0,11.0));xy=land[i,:2]+d*offset
 slope=(land[i,2]-shore[i,2])/max(.01,np.linalg.norm(land[i,:2]-shore[i,:2]))
 front[i]=[xy[0],xy[1],land[i,2]+offset*slope];offsets.append(offset)
# Per-view source contour checks in world coords; bounded differences reflect
# approximate hedge height and manual front/upper edge interpretation.
marks=json.load(open(R/'original-corridor-west-projected-features-private.json'))['hedge'];xy=np.array([p['world'][:2]for p in marks])-o;err=xy@q-(sp(xy@f)-.4)
rec=dict(stations=ss.tolist(),front=front.tolist(),outwardLand=direction.tolist(),widthM=.85,heightM=1.10,frontOffsetFromOldLandM=offsets,bins=results,qualifiedBins=int(ok.sum()),supportedPoints=int(sum(r['points'] for r,good in zip(results,ok) if good)),projectedMarkMedianDifferenceM=float(np.median(abs(err))),projectedMarkP90DifferenceM=float(np.percentile(abs(err),90)),limits='Corroborated low vegetation/terrain-labelled depth peak; hedge front assumes 0.4m inward from peak, height1.10 width.85m from source appearance. Smooth inferred interpolation, 1 sparse terminal bin rejected, clamped outside supported span. Not surveyed hedge geometry.')
(R/'original-corridor-hedge-fit-private.json').write_text(json.dumps(rec,indent=2));print({k:v for k,v in rec.items() if k not in ('stations','front','outwardLand','frontOffsetFromOldLandM','bins')},'extension range',min(offsets),max(offsets),flush=True)
