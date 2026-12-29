"""Infer the observed open-plaza parapet path from stationary wall/fence depth
and source photograph shape. No hedge within the source-visible open region."""
import json,numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'); D=json.load(open(R/'original-corridor-third-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);s0=np.linspace(D['stationStart'],D['stationEnd'],len(V));land=V[:,-1,:];u=land[:,:2]-V[:,15,:2];u/=np.linalg.norm(u,axis=1)[:,None]
P=np.load(R/'original-corridor-third-landward-source-points-private.npz');s=P['station'];x=P['lateralFromDeckEdge'];h=P['heightFromDeckEdge'];v=P['view'];k=P['label'];r=[]
for st in np.arange(185,224,4):
 m=(abs(s-st)<3.5)&(x>6.7)&(x<11)&(h>.18)&(h<1.5)&np.isin(k,(3,4))
 if m.sum()<25 or len(set(v[m]))<3:continue
 # Close visible face is bounded by the front quartile of wall/fence points.
 train=m&(v%3!=0);test=m&(v%3==0)
 if train.sum()<18 or test.sum()<8:continue
 offset=float(np.clip(np.percentile(x[train],25),7.4,9.5));upper=float(np.clip(np.percentile(h[train],75),.63,1.08))
 r.append(dict(station=float(st),offsetM=offset,upperM=upper,records=int(m.sum()),views=len(set(v[m])),validationCount=int(test.sum()),validationMedianOffsetResidualM=float(np.median(abs(x[test]-offset)))))
assert len(r)>=6
R0=np.array([[q['station'],q['offsetM'],q['upperM']]for q in r]);ss=np.linspace(183.5,223.0,160);off=gaussian_filter1d(np.interp(ss,R0[:,0],R0[:,1]),4);height=gaussian_filter1d(np.interp(ss,R0[:,0],R0[:,2]),4)
front=np.stack([np.interp(ss,s0,land[:,i])for i in range(3)],1);U=np.stack([np.interp(ss,s0,u[:,i])for i in range(2)],1);U/=np.linalg.norm(U,axis=1)[:,None];front[:,:2]+=U*off[:,None]
F=json.load(open(R/'original-corridor-third-landward-fit-private.json'));front[:,2]+=np.interp(ss,F['stations'],F['slope'])*off
(R/'original-corridor-third-wall-fit-private.json').write_text(json.dumps(dict(stations=ss.tolist(),front=front.tolist(),outwardLand=U.tolist(),height=height.tolist(),records=r,limits='Bounds from independently observed wall/fence-labelled points; exact masonry shape and cross-section inferred from source images; not survey-certified.'),indent=2))
print('Wall',len(r),'supported bins, records',sum(q['records']for q in r),'median validation offset error',np.median([q['validationMedianOffsetResidualM']for q in r]),'height',height.min(),height.max())
