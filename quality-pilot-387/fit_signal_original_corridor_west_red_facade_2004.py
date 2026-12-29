"""Fit the short historic red-brick frontage from manually identified
training-only source crop regions and already reconstructed multiview
architectural tracks. No user holdout ROI is used."""
import json,numpy as np
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-west-architecture-points-private.npz');p=D['world'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C={q['row']:q for q in json.load(open(R/'original-corridor-west-reference-cameras-private.json'))};marks=json.load(open(R/'original-corridor-west-red-rois-private.json'));supports=np.zeros(len(p),int)
for a in marks:
 row,bbox=a;q=C[row];assert q['part']=='train';v=(p-np.array(q['cameraLocalM']))@np.array(q['cameraFrame']).T;xy=np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None];x0,y0,x1,y1=bbox;m=(v[:,2]>0)&(xy[:,0]>x0)&(xy[:,0]<x1)&(xy[:,1]>y0)&(xy[:,1]<y1);supports+=m
P=p[supports>=3]@B.T;rng=np.random.default_rng(1203);best=None
for _ in range(500):
 i,j=rng.integers(0,len(P),2);v=P[j,:2]-P[i,:2];ln=np.linalg.norm(v)
 if ln<3:continue
 t=v/ln;u=np.array([-t[1],t[0]]);a=abs((P[:,:2]-P[i,:2])@u)<.4
 if best is None or a.sum()>best.sum():best=a
assert best is not None and best.sum()>=12
v=P[best];o=v[:,:2].mean(0);_,_,vv=np.linalg.svd(v[:,:2]-o,full_matrices=False);t=vv[0];u=np.array([-t[1],t[0]]);lo,hi=np.percentile((v[:,:2]-o)@t,[1,99]);z=np.percentile(v[:,2],[2,98]);res=np.median(abs((v[:,:2]-o)@u));d=dict(name='red-frontage',center=o.tolist(),tangent=t.tolist(),normal=u.tolist(),along=[float(lo),float(hi)],height=z.tolist(),points=len(v),medianResidualM=float(res),limits='Short red-brick frontage from 3+ agreeing source-training-marked views; bounded facade surface.')
(R/'original-corridor-west-facade-red-plane-private.json').write_text(json.dumps(d,indent=2));print('ROI candidates',len(P),'plane',d,flush=True)
