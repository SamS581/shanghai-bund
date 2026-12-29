"""Continuous next-region hedge path using both adjacent source-depth
networks. Penalize discontinuous lateral jumps between supported low
vegetation/terrain clusters, then anchor exact existing hedge endpoint.
Profile is inferred from source; never consider every vegetation point hedge."""
import numpy as np,json
from pathlib import Path
from scipy.interpolate import UnivariateSpline
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');A=json.load(open(R/'original-corridor-refined-deck-private.json'));B=json.load(open(R/'original-corridor-next-refined-deck-private.json'));H=json.load(open(R/'original-corridor-hedge-fit-private.json'));old=np.asarray(A['landedge']);land=np.asarray(B['landedge']);shore=np.asarray(B['shore']);origin=old[0,:2];f=land[-1,:2]-origin;f/=np.linalg.norm(f);q=np.array([-f[1],f[0]]);p=(np.r_[old,land[1:]][:,:2]-origin);extent=float((p@f).max());D=[np.load(R/'original-corridor-landward-source-points-private.npz'),np.load(R/'original-corridor-next-landward-source-points-private.npz')];p=np.concatenate([d['world'][:,:2] for d in D])-origin;x=p@f;y=p@q;h=np.concatenate([d['heightFromDeckEdge']for d in D]);k=np.concatenate([d['label']for d in D]);views=np.concatenate([d['view']for d in D])
xs=np.arange(2.5,extent+2.6,5.);ys=np.arange(-2,16,.5);quality=np.full((len(xs),len(ys)),-12.);counts=np.zeros_like(quality,int);vs=np.zeros_like(counts)
for i,s in enumerate(xs):
 m=(abs(x-s)<2.5)&np.isin(k,(8,9))&(h>.45)&(h<1.6)
 for j,z in enumerate(ys):
  a=m&(abs(y-z)<.5);n=len(np.unique(views[a]));cnt=int(a.sum());counts[i,j]=cnt;vs[i,j]=n
  if cnt>=15 and n>=3:quality[i,j]=np.log1p(cnt)*(min(n,15)/15)**.25
trans=-1.1*((ys[:,None]-ys[None,:])/1.)**2;trans[abs(ys[:,None]-ys[None,:])>2.0]=-1.e5
dp=quality[0].copy();prev=[]
for i in range(1,len(xs)):
 a=dp[:,None]+trans;idx=a.argmax(0);prev.append(idx);dp=a[idx,np.arange(len(ys))]+quality[i]
j=int(dp.argmax());track=[j]
for a in prev[::-1]:j=int(a[j]);track.append(j)
track=np.array(track[::-1]);Y=ys[track];N=counts[np.arange(len(xs)),track];K=vs[np.arange(len(xs)),track];ok=(N>=15)&(K>=3);assert ok.sum()>=20
fit=UnivariateSpline(xs[ok],Y[ok],w=np.sqrt(np.minimum(N[ok],500)/500),s=2.2,k=3,ext=3)
ss=np.linspace(B['stationStart'],B['stationEnd'],len(land));u=land[:,:2]-shore[:,:2];u/=np.linalg.norm(u,axis=1)[:,None];front=land.copy();offset=[]
for i in range(len(land)):
 d=u[i];v=0.
 for j in range(5):
  xy=land[i,:2]+d*v;xx=(xy-origin)@f;yy=(xy-origin)@q;v+=(float(fit(xx))-.4-yy)/max(.4,d@q)
 v=float(np.clip(v,0,10.5));xy=land[i,:2]+d*v;slope=(land[i,2]-shore[i,2])/max(.01,np.linalg.norm(land[i,:2]-shore[i,:2]));front[i]=[xy[0],xy[1],land[i,2]+v*slope];offset.append(v)
# Exact adjacent existing hedge endpoint; a bounded 5m transition is
# explicitly inferred to maintain visual continuity, never claimed surveyed.
actual=np.asarray(H['front'])[-1];delta=actual-front[0];front+=np.clip(1-(ss-ss[0])/5.,0,1)[:,None]*delta
rec=dict(stations=ss.tolist(),front=front.tolist(),outwardLand=u.tolist(),widthM=.85,heightM=1.10,frontOffsetFromOldLandM=offset,bins=[dict(x=float(a),offset=float(b),points=int(c),sourceViews=int(d))for a,b,c,d in zip(xs,Y,N,K)],qualifiedBins=int(ok.sum()),supportedPoints=int(N[ok].sum()),endpointSeamM=float(np.linalg.norm(front[0]-actual)),limits='Combined actual two-region low vegetation/terrain depth clusters and continuity-constrained path. 5m exact seam transition inferred; hedge profile and ground apron width bounded assumptions, not surveyed.')
(R/'original-corridor-next-hedge-fit-private.json').write_text(json.dumps(rec,indent=2));print({k:v for k,v in rec.items() if k not in ('stations','front','outwardLand','frontOffsetFromOldLandM','bins')},'new offset range',min(offset),max(offset),flush=True)
