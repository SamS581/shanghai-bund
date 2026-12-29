"""Combine overlapping training-only multiview architecture tracks into
one bounded physical relief grid. Reserve spatial bins, not individual
duplicates, to test depth prediction. The mesh remains inferred between
points; whole-photo validation is separate."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
P=json.load(open(R/'original-corridor-west-facade-planes-private.json'))[0]
A=np.load(R/'original-corridor-west-architecture-points-private.npz');B=np.load(R/'original-corridor-next-west-architecture-points-private.npz')
xyz=np.concatenate([q['world'] for q in (A,B)])[:,[0,2,1]]*[1,-1,1]
vs=np.concatenate([q['views'] for q in (A,B)]);err=np.concatenate([q['medianPx'] for q in (A,B)])
# deduplicate overlapping camera tracks in physical space
key=np.floor(xyz/.17).astype(int);_,idx=np.unique(key,axis=0,return_index=True);xyz=xyz[idx];vs=vs[idx];err=err[idx]
o=np.asarray(P['center']);n=np.asarray(P['normal']);t=np.asarray(P['tangent']);lo,hi=P['along'];z0,z1=P['height']
xs=(xyz[:,:2]-o)@t;ys=xyz[:,2];delta=(xyz[:,:2]-o)@n
# extend existing bounded shell only where new actual tracks corroborate it
base=(xs>lo-22)&(xs<hi+22)&(ys>z0-4)&(ys<z1+12)&(abs(delta)<2.5)
allx=xs[base];ally=ys[base];lo=min(lo,float(np.percentile(allx,1)));hi=max(hi,float(np.percentile(allx,99)));z0=min(z0,float(np.percentile(ally,1)));z1=max(z1,float(np.percentile(ally,99)))
m=base&(xs>=lo)&(xs<=hi)&(ys>=z0)&(ys<=z1)
xy=np.c_[xs[m],ys[m]];d=delta[m];weight=np.sqrt(vs[m])/(1+err[m])
# all tracks sharing a 0.75m cell are allocated together.
g=np.floor(xy/.75).astype(int);unique,group=np.unique(g,axis=0,return_inverse=True);rng=np.random.default_rng(1208);held=rng.permutation(len(unique))[::5];hold=np.flatnonzero(np.isin(group,held));train=np.flatnonzero(~np.isin(group,held))
def predict(q,ids,radius=3.0):
    tr=cKDTree(xy[ids]);dist,j=tr.query(q,k=min(16,len(ids)),distance_upper_bound=radius);ok=np.isfinite(dist);a=np.zeros(len(q));valid=ok.sum(1)>=3
    for i in np.flatnonzero(valid):
        k=ids[j[i,ok[i]]];v=d[k];w=weight[k]/(.55+dist[i,ok[i]])**1.5;u=np.argsort(v);w=w[u];v=v[u];a[i]=v[np.searchsorted(np.cumsum(w),w.sum()/2)]
    return np.clip(a,-2.2,2.2),valid
a,valid=predict(xy[hold],train);e0=np.abs(d[hold][valid]);e1=np.abs(d[hold][valid]-a[valid])
rec=dict(tracks=len(d),distinctSpatialBins=len(unique),heldOutTrainingTracks=len(hold),supportedHeldOut=int(valid.sum()),priorMedianM=float(np.median(e0)),predictedMedianM=float(np.median(e1)),priorMeanM=float(e0.mean()),predictedMeanM=float(e1.mean()))
rec['selected']=bool(len(e1)>30 and rec['predictedMedianM']<.9*rec['priorMedianM'] and rec['predictedMeanM']<rec['priorMeanM'])
x=np.linspace(lo,hi,int(np.ceil((hi-lo)/.45))+1);y=np.linspace(z0,z1,int(np.ceil((z1-z0)/.45))+1);S,Y=np.meshgrid(x,y)
a,v=predict(np.c_[S.ravel(),Y.ravel()],np.arange(len(d)));shape=S.shape;g=a.reshape(shape);vv=v.reshape(shape).astype(float);soft=gaussian_filter(vv,.7);smooth=gaussian_filter(g*vv,.7)/np.maximum(soft,.001);smooth*=np.clip(soft*1.6,0,1)
rec.update(gridShape=list(shape),supportedGrid=int(v.sum()),totalGrid=len(v),limits='Overlapping source training tracks deduplicated and assigned to spatial groups, evaluated on withheld groups. Bounded inferred physical surface; separate novel-view tests still required.')
P.update(along=[lo,hi],height=[z0,z1],points=len(d),medianResidualM=float(np.median(abs(d))),limits=rec['limits'])
np.savez_compressed(R/'original-corridor-west-joined-relief-private.npz',x=x,z=y,offset=smooth,support=vv)
(R/'original-corridor-west-joined-relief-plane-private.json').write_text(json.dumps(P,indent=2))
(R/'original-corridor-west-joined-relief-metrics-private.json').write_text(json.dumps(rec,indent=2))
print(json.dumps(rec),flush=True);print('width/height',hi-lo,z1-z0,flush=True)
