"""Recover discrete low tree-canopy clusters behind source-aligned hedge.
Depth points constrain approximate crown positions and bounds; trunks and
sparse foliage geometry would be inferred, not scanned."""
import numpy as np,json
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-landward-source-points-private.npz');H=json.load(open(R/'original-corridor-hedge-fit-private.json'));front=np.array(H['front']);u=np.c_[np.array(H['outwardLand']),np.zeros(len(front))]
m=(D['label']==8)&(D['heightFromDeckEdge']>1.75);p=D['world'][m];view=D['view'][m];dist,ii=cKDTree(front[:,:2]).query(p[:,:2]);side=np.sum((p[:,:2]-front[ii,:2])*u[ii,:2],axis=1);station=np.array(H['stations'])[ii];height=p[:,2]-front[ii,2];good=(side>.05)&(side<5.5)&(height>1.65)&(height<6.0)
p=p[good];view=view[good];station=station[good];height=height[good];side=side[good];bins=np.arange(H['stations'][0],H['stations'][-1]+.5,.6);mid=(bins[:-1]+bins[1:])/2;hist=np.histogram(station,bins)[0];smooth=gaussian_filter1d(hist.astype(float),1.25);peaks,_=find_peaks(smooth,height=9,distance=5,prominence=5);out=[]
for k in peaks:
 st=mid[k];d=abs(station-st)<1.9;points=int(d.sum());views=len(np.unique(view[d]))
 if points<24 or views<4:continue
 a=p[d];c=np.median(a,axis=0);extent=np.percentile(a,[8,92],axis=0);lo=float(np.percentile(height[d],10));hi=float(np.percentile(height[d],92));out.append(dict(station=float(st),center=c.tolist(),extent=extent.tolist(),heightAboveDeck=[lo,hi],points=points,sourceViews=views,limits='Depth-derived canopy location and robust bounds; exact trunk location and branching inferred.'))
(R/'original-corridor-tree-clusters-private.json').write_text(json.dumps(out,indent=2));print('confirmed clusters',len(out),'point support',sum(q['points']for q in out),[(round(q['station'],1),q['points'],q['sourceViews'],[round(z,1)for z in q['heightAboveDeck']])for q in out],flush=True)
