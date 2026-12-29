"""Constrain an approximate broadleaf proxy row from corroborated future
crown evidence. Fit clusters in shared XY, preserve real station/lateral
bounds and don't interpolate across empty evidence. Roots and species inferred."""
import json,numpy as np
from pathlib import Path
from scipy.cluster.vq import kmeans2
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-future-canopy-corroborated-private.npz');P=D['world'];st=D['station'];lat=D['lateral'];ht=D['heightAboveSourceCamera'];views=D['views'];good=(lat>5.5)&(lat<26.0)&(ht>.5);P=P[good];st=st[good];lat=lat[good];ht=ht[good];views=views[good]
seeds=[]
for s0 in np.arange(248.5,float(st.max())+1,5.6):
 m=(abs(st-s0)<3.1)
 if m.sum()<55:continue
 if np.percentile(lat[m],90)-np.percentile(lat[m],10)>7:
  cut=np.median(lat[m]);parts=[m&(lat<cut),m&(lat>=cut)]
 else:parts=[m]
 for q in parts:
  if q.sum()>=45:seeds.append(np.median(P[q,:2],axis=0))
assert len(seeds)>=8
cent,labels=kmeans2(P[:,:2],np.asarray(seeds),minit='matrix',iter=25,missing='warn');out=[];rng=np.random.default_rng(1229)
for i,c in enumerate(cent):
 m=labels==i
 if m.sum()<70 or np.median(views[m])<2:continue
 p=P[m];q=np.percentile(p,[8,92],axis=0);extent=q[1]-q[0]
 if extent[2]<1.4 or min(extent[:2])<.9 or np.median(ht[m])<1.0:continue
 loc=np.median(p,axis=0);out.append(dict(baseXY=loc[:2].tolist(),topZ=float(q[1,2]+.30),bottomSourceZ=float(q[0,2]),crownExtentM=np.clip(extent[:2]*1.18,3.0,9.5).tolist(),sourceCells=int(m.sum()),medianViews=float(np.median(views[m])),station=float(np.median(st[m])),lateralM=float(np.median(lat[m])),yaw=float(rng.uniform(-np.pi,np.pi)),rootInferred=True))
out=sorted(out,key=lambda q:q['station']);assert len(out)>=8
(R/'original-corridor-future-canopy-layout-private.json').write_text(json.dumps(dict(placements=out,sourceCells=len(P),limits='Source constrained crown extents over unwalk-tested future geographic context; approximate roots and CC0 broadleaf forms. No invented counts as verified survey.'),indent=2));print('qualified future crown clusters',len(out),'supported cells',sum(x['sourceCells']for x in out),'station',out[0]['station'],out[-1]['station'])
