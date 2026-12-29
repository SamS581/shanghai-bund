"""Create a fictional anonymous crowd inspired by aggregate training-image
counts. Independent of actual individual positions. Keep a 1.5 m central
path, bounded spacing and clearance from modeled railing."""
import numpy as np,json,sys
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-third-refined-deck-private.json'));V=np.array(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));C=json.load(open(R/'original-corridor-third-anonymous-visitor-density-private.json'));f=RegularGridInterpolator((ss,np.linspace(0,1,31)),V,bounds_error=True);rng=np.random.default_rng(1216);placements=[];last=[];natural='--natural' in sys.argv;extended='--extended' in sys.argv or natural;E=json.load(open(R/'original-corridor-third-landward-extension-private.json'));EV=np.asarray(E['vertices']).reshape(-1,31,3);ef=RegularGridInterpolator((ss,np.linspace(0,1,31)),EV,bounds_error=True);K=np.asarray(json.load(open(R/'original-corridor-third-kiosk-fit-private.json'))['points']).mean(0)
for q in C['segments']:
 i=q['relativeSegment'];start=ss[0]+10*i+.45;end=min(ss[0]+10*(i+1)-.45,ss[-1]-.45)
 if end<=start:continue
 med=np.array(q['medianVisibleConnectedComponentsByBand']);N=int(np.clip(round(med.sum()*(1.90 if natural else (1.60 if extended else 1.12))),6 if extended else 4,46 if natural else (38 if extended else 26)));attempt=0;accepted=0
 while accepted<N and attempt<400:
  attempt+=1;st=rng.uniform(start,end);w=np.linalg.norm(f([st,1])[0,:2]-f([st,0])[0,:2]);marg=min(.15,.55/w);center=f([st,.5])[0];band=int(rng.choice([0,1,2],p=(med+1)/(med.sum()+3)))
  if natural and rng.random()<.20:band=0
  if band==0:t=rng.uniform(marg,min(.18,1.8/w))
  elif band==2:t=rng.uniform(max(.82,1-1.8/w),1-marg)
  else:
   lo=.2;hi=.8;t=rng.uniform(lo,hi)
  
  placeExtension=bool(extended and band!=0 and rng.random()<.37)
  ew=np.linalg.norm(ef([st,1])[0,:2]-ef([st,0])[0,:2])
  if placeExtension and ew>2.:
   p=ef([st,rng.uniform(.15,min(.82,1-.65/ew))])[0]
  else:
   placeExtension=False;p=f([st,t])[0]
  if np.linalg.norm(p[:2]-K[:2])<1.35:continue
  if np.linalg.norm(p[:2]-center[:2])<.9:continue
  if any(np.linalg.norm(w0[:2]-p[:2])<.76 for w0 in last):continue
  last.append(p);accepted+=1
  yaw=float(rng.uniform(-np.pi,np.pi));activity='random pose'
  if natural:
   path=f([min(st+.4,ss[-1]),.5])[0]-f([max(st-.4,ss[0]),.5])[0];rail=f([st,0])[0]-f([st,1])[0]
   desired=rail if band==0 else path*(1 if rng.random()<.53 else -1)
   yaw=float(np.arctan2(desired[1],desired[0])+rng.normal(0,.24));activity='railward orientation' if band==0 else 'approximate along-path direction'
  placements.append(dict(world=p.tolist(),station=float(st),fraction=float(t),onLandwardExtension=placeExtension,yaw=yaw,activity=activity,scale=float(rng.uniform(.91,1.08)),prototypeIndex=int(rng.integers(0,127))))
pts=np.array(last);dist=cKDTree(pts[:,:2]).query(pts[:,:2],k=2)[0][:,1];assert dist.min()>=.76-1e-5
(R/('original-corridor-third-synthetic-visitor-natural-layout-private.json' if natural else ('original-corridor-third-synthetic-visitor-extended-layout-private.json' if extended else 'original-corridor-third-synthetic-visitor-layout-private.json'))).write_text(json.dumps(dict(placements=placements,minimumSpacingM=float(dist.min()),count=len(placements),limits='Fictional anonymous crowd, randomized positions and appearance, central path kept open; no source identities or individual tracks.'),indent=2));print('synthetic visitor positions',len(placements),'nearest spacing',float(dist.min()))
