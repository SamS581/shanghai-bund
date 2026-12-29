"""Fit a bounded lower-road plane only from independently matched training
feature tracks. Reserve disjoint tracks for depth-plane error. Reject if
support is too sparse, sloped or inconsistent; never extrapolate whole city."""
import json,numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-third-lower-street-marked-sift-tracks-private.json'));P=np.array([q['world']for q in D])[:,[0,2,1]]*[1,-1,1] if D else np.empty((0,3));n=len(P);report=dict(tracks=n,selected=False)
if n>=10:
 origin=np.median(P[:,:2],0);xy=P[:,:2]-origin;X=np.c_[xy,np.ones(n)];z=P[:,2];rng=np.random.default_rng(1228);test=rng.permutation(n)[:max(3,n//4)];train=np.setdiff1d(np.arange(n),test);best=None
 for _ in range(1000):
  ix=rng.choice(train,3,False)
  if abs(np.linalg.det(X[ix]))<.4:continue
  a=np.linalg.solve(X[ix],z[ix])
  if np.linalg.norm(a[:2])>.18:continue
  ok=train[abs((X@a-z)[train])<.35]
  if best is None or len(ok)>len(best[1]):best=(a,ok)
 if best and len(best[1])>=7:
  a0,ids=best;fit=least_squares(lambda a:X[ids]@a-z[ids],a0,loss='soft_l1',f_scale=.13).x;res=abs(X@fit-z);te=res[test];base=abs(z[test]-np.median(z[ids]));ok=res<.4
  try:hull=ConvexHull(P[ok,:2]);area=float(hull.volume)
  except:area=0.;hull=None
  report.update(trainingTracks=len(train),reservedTracks=len(test),inlierTracks=int(ok.sum()),medianReservedResidualM=float(np.median(te)),medianReservedConstantHeightResidualM=float(np.median(base)),slope=float(np.linalg.norm(fit[:2])),supportedHullM2=area,plane=fit.tolist(),origin=origin.tolist(),hull=P[ok,:2][hull.vertices].tolist() if hull else [])
  report['selected']=bool(len(ids)>=7 and np.median(te)<.45 and np.mean(te<.7)>=.6 and np.linalg.norm(fit[:2])<.18 and area>30)
report['limits']='Training-track-only bounded lower road plane; disjoint reserved feature tracks, not wholly withheld photo test. No selected plane when insufficient support.'
(R/'original-corridor-third-lower-street-marked-sift-plane-private.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items()if k not in ('plane','origin','hull')})
