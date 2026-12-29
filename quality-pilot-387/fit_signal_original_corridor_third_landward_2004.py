"""Fit the third region's actual landward paving extent from supported
station/offset/height points. In the open plaza, do not extrapolate the hedge.
Independent training-camera split checks the local slope, not a whole-photo
held-out appearance score."""
import json,numpy as np
from pathlib import Path
from scipy.ndimage import median_filter,gaussian_filter1d
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=json.load(open(R/'original-corridor-third-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));edge=V[:,-1,:];u=edge[:,:2]-V[:,15,:2];u/=np.linalg.norm(u,axis=1)[:,None]
P=np.load(R/'original-corridor-third-landward-source-points-private.npz');s=P['station'];x=P['lateralFromDeckEdge'];z=P['heightFromDeckEdge'];g=P['label'];view=P['view'];records=[]
for st in np.arange(ss[0],ss[-1]+2,4):
 m=(abs(s-st)<3)&(x>.1)&(x<12)&(abs(z)<.38)&np.isin(g,(0,1))
 if m.sum()<80 or len(np.unique(view[m]))<4:continue
 # Identify contiguous supported 0.5 m bins rather than blindly use a percentile.
 widths=[]
 for b in np.arange(.5,12.1,.5):
  q=m&(x>=b-.5)&(x<b)
  if q.sum()>=24 and len(np.unique(view[q]))>=3:widths.append(b)
 if not widths:continue
 # Explicit near planting limit from training photos; central plaza is open.
 end=float(np.percentile(widths,90))
 if st<183.1 or st>=225: end=min(end,2.15)
 else:end=min(end,7.9)
 m&=(x<end)
 if m.sum()<50:continue
 fit=m&(view%3!=0);test=m&(view%3==0)
 if fit.sum()<40 or test.sum()<20:continue
 slope=float(np.clip(np.median(z[fit]/np.maximum(.4,x[fit])),-.065,.065))
 old=float(np.median(abs(z[test])));new=float(np.median(abs(z[test]-slope*x[test])))
 if new>old:slope=0.
 records.append(dict(station=float(st),widthM=end,slope=slope,points=int(m.sum()),views=len(np.unique(view[m])),validationPoints=int(test.sum()),flatMedianHeightResidualM=old,fitMedianHeightResidualM=min(old,new)))
r=np.array([[t['station'],t['widthM'],t['slope']] for t in records]);assert len(r)>12
width=gaussian_filter1d(np.interp(ss,r[:,0],r[:,1]),2);slope=gaussian_filter1d(np.interp(ss,r[:,0],r[:,2]),2)
front=edge.copy();front[:,:2]+=u*width[:,None];front[:,2]+=slope*width
(R/'original-corridor-third-landward-fit-private.json').write_text(json.dumps(dict(stations=ss.tolist(),front=front.tolist(),width=width.tolist(),slope=slope.tolist(),records=records,limits='Training-only depth supports open plaza extension; outermost stripe and wall profile inferred and unobserved pixels explicitly masked.'),indent=2))
print(len(records),'qualified width stations',int(sum(t['points']for t in records)),'overlapping support records; width range',float(width.min()),float(width.max()),'mean median residual',float(np.mean([t['flatMedianHeightResidualM']for t in records])),float(np.mean([t['fitMedianHeightResidualM']for t in records])))
