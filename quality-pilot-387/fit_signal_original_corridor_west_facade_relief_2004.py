"""Estimate bounded façade-depth relief from cross-supported architectural
tracks near the measured primary plane. Hold out a fixed subset of those
training tracks to evaluate depth prediction before building. No source
whole-photo reserve used."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=json.load(open(R/'original-corridor-west-facade-planes-private.json'))[0];D=np.load(R/'original-corridor-west-architecture-points-private.npz');xyz=D['world'][:,[0,2,1]]*[1,-1,1];o=np.asarray(P['center']);n=np.asarray(P['normal']);t=np.asarray(P['tangent']);lo,hi=P['along'];z0,z1=P['height'];x=(xyz[:,:2]-o)@t;y=xyz[:,2];delta=(xyz[:,:2]-o)@n;m=(x>=lo)&(x<=hi)&(y>=z0)&(y<=z1)&(abs(delta)<1.9);xy=np.c_[x[m],y[m]];d=delta[m];weight=np.sqrt(D['views'][m])/(1+D['medianPx'][m]);rng=np.random.default_rng(1206);order=rng.permutation(len(d));hold=order[::5];train=np.setdiff1d(order,hold)
def predict(q,ids,radius=2.7):
 tree=cKDTree(xy[ids]);dist,j=tree.query(q,k=min(12,len(ids)),distance_upper_bound=radius);ok=np.isfinite(dist);a=np.zeros(len(q));valid=ok.sum(1)>=3
 for i in np.flatnonzero(valid):
  k=ids[j[i,ok[i]]];v=d[k];w=weight[k]/(.55+dist[i,ok[i]])**1.5;u=np.argsort(v);w=w[u];v=v[u];a[i]=v[np.searchsorted(np.cumsum(w),w.sum()/2)]
 return np.clip(a,-1.35,1.35),valid
a,valid=predict(xy[hold],train);e0=np.abs(d[hold][valid]);e1=np.abs(d[hold][valid]-a[valid]);rec=dict(tracks=len(d),heldOutTrainingTracks=len(hold),supportedHeldOut=int(valid.sum()),priorMedianM=float(np.median(e0)),predictedMedianM=float(np.median(e1)),priorMeanM=float(e0.mean()),predictedMeanM=float(e1.mean()))
rec['selected']=bool(len(e1)>30 and rec['predictedMedianM']<.9*rec['priorMedianM'] and rec['predictedMeanM']<rec['priorMeanM'])
xs=np.linspace(lo,hi,int(np.ceil((hi-lo)/.6))+1);ys=np.linspace(z0,z1,int(np.ceil((z1-z0)/.6))+1);S,Y=np.meshgrid(xs,ys);p=np.c_[S.ravel(),Y.ravel()];a,v=predict(p,np.arange(len(d)));shape=S.shape;g=a.reshape(shape);vv=v.reshape(shape).astype(float);soft=gaussian_filter(vv,.7);smooth=gaussian_filter(g*vv,.7)/np.maximum(soft,.001);smooth*=np.clip(soft*1.6,0,1);rec.update(gridShape=list(shape),supportedGrid=int(v.sum()),totalGrid=len(v),limits='Bounded interpolated facade depth from three-view architectural landmarks. Internal validation on distinct held-out training tracks, not whole-photo novel views. Unobserved regions remain on prior plane.')
np.savez_compressed(R/'original-corridor-west-facade-relief-private.npz',x=xs,z=ys,offset=smooth,support=vv);(R/'original-corridor-west-facade-relief-metrics-private.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)
