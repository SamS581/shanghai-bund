"""Fit a visually observed landward hedge/seat-border context from training
vegetation cells. Short missing longitudinal spans interpolated only in the
source-visible hedge run; stone seat profile inferred, not a measured wall."""
import numpy as np,json
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-remaining-low-vegetation-colored-private.npz');V=D['world'];s=D['station'];lat=D['lateralFromEdgeM'];h=D['heightAboveDeckEdgeM'];views=D['views'];C=D['color']/255;valid=D['supported']
G=json.load(open(R/'original-corridor-sixth-refined-deck-private.json'));W=np.asarray(G['vertices']).reshape(-1,31,3);ss=np.linspace(G['stationStart'],G['stationEnd'],len(W));e=W[:,-1];cross=e-W[:,0];cross[:,2]=0.;cross/=np.linalg.norm(cross,axis=1,keepdims=True)
knots=[]
for st in np.arange(442.,480.,5.):
 m=(abs(s-st)<2.8)&(lat>-.65)&(lat<3.65)&(h>.55)&(h<1.8)
 if m.sum()<8:continue
 # Narrow near-edge mode, avoid mixing distant trees/other beds.
 center=np.median(lat[m]);m&=abs(lat-center)<1.25
 if m.sum()<8:continue
 knots.append(dict(station=float(st),sourceCells=int(m.sum()),sourceMedianViews=float(np.median(views[m])),lateralMedianM=float(np.median(lat[m])),topHeightM=float(np.percentile(h[m],88)),sourceColorMedian=np.median(C[m&valid]if (m&valid).sum()>4 else C[m],axis=0).tolist()))
assert len(knots)>=5
start=max(float(ss[0]),knots[0]['station']-2);end=min(knots[-1]['station']+2,480.0);samples=np.linspace(start,end,int(np.ceil((end-start)/.35))+1);ks=np.asarray([q['station']for q in knots]);KL=np.asarray([q['lateralMedianM']for q in knots]);KH=np.asarray([q['topHeightM']for q in knots]);lat0=gaussian_filter1d(np.interp(samples,ks,KL),2.);top=gaussian_filter1d(np.interp(samples,ks,KH),2.);# maintain the original walkable edge and a minimum clearance
lat0=np.maximum(lat0,.75);top=np.clip(top,1.05,1.65)
cent=np.stack([np.interp(samples,ss,e[:,i])for i in range(3)],-1);u=np.stack([np.interp(samples,ss,cross[:,i])for i in range(3)],-1);u/=np.linalg.norm(u,axis=1,keepdims=True);cent+=u*lat0[:,None];col=np.median([q['sourceColorMedian']for q in knots],axis=0)
rec=dict(stationStart=start,stationEnd=end,lengthM=end-start,knots=knots,sampledStations=samples.tolist(),centers=cent.tolist(),sides=u.tolist(),topHeightsM=top.tolist(),sourceMedianSRGB=col.tolist(),geometryLimits='Observed hedge visible in training source photos; source vegetation depth cells constrain position and crown height, short gaps interpolated along one visible band. Stone seat profile, exact widths, leaves and root inferred; preserve walkable original deck.')
(R/'original-corridor-sixth-hedge-band-prep-private.json').write_text(json.dumps(rec,indent=2));print({k:v for k,v in rec.items()if k not in ('knots','sampledStations','centers','sides','topHeightsM')},'knots',len(knots),'cells',sum(q['sourceCells']for q in knots))
