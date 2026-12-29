"""Fit low stone seating/plinth front along source-supported planted section.
Separate from the tall open-plaza parapet. Source label 3 low masonry points
and held-out training-camera groups constrain front position and height;
seat depth and stone cap modeled."""
import json,numpy as np
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-third-refined-deck-private.json'));V=np.array(D['vertices']).reshape(-1,31,3);s0=np.linspace(D['stationStart'],D['stationEnd'],len(V));land=V[:,-1,:];u=land[:,:2]-V[:,15,:2];u/=np.linalg.norm(u,axis=1)[:,None]
P=np.load(R/'original-corridor-third-landward-source-points-private.npz');s=P['station'];x=P['lateralFromDeckEdge'];h=P['heightFromDeckEdge'];v=P['view'];k=P['label'];bins=[]
for st in np.arange(229,256,2):
 m=(abs(s-st)<2.4)&(x>.5)&(x<3.6)&(h>.07)&(h<.62)&(k==3)
 if m.sum()<32 or len(set(v[m]))<3:continue
 train=m&(v%3!=0);test=m&(v%3==0)
 if train.sum()<22 or test.sum()<8:continue
 off=float(np.percentile(x[train],25));upper=float(np.clip(np.percentile(h[train],86),.32,.58));e=float(np.median(abs(x[test]-off)))
 if e>.75:continue
 bins.append(dict(station=float(st),offsetM=off,upperM=upper,records=int(m.sum()),views=len(set(v[m])),heldOutPoints=int(test.sum()),heldOutMedianOffsetM=e))
assert len(bins)>=4,bins
# Break at actual unsupported station gaps. Longest continuous qualified run only.
chunks=[]
for bin in bins:
 if not chunks or bin['station']-chunks[-1][-1]['station']>4:chunks.append([bin])
 else:chunks[-1].append(bin)
seg=max(chunks,key=len);assert len(seg)>=4
a=np.array([[p['station'],p['offsetM'],p['upperM']] for p in seg]);ss=np.linspace(a[0,0]-1,a[-1,0]+1,100);off=gaussian_filter1d(np.interp(ss,a[:,0],a[:,1]),3);height=gaussian_filter1d(np.interp(ss,a[:,0],a[:,2]),3)
front=np.stack([np.interp(ss,s0,land[:,i])for i in range(3)],1);U=np.stack([np.interp(ss,s0,u[:,i])for i in range(2)],1);U/=np.linalg.norm(U,axis=1)[:,None];front[:,:2]+=U*off[:,None];F=json.load(open(R/'original-corridor-third-landward-fit-private.json'));front[:,2]+=np.interp(ss,F['stations'],F['slope'])*off
rec=dict(stations=ss.tolist(),front=front.tolist(),outwardLand=U.tolist(),height=height.tolist(),records=seg,limits='Low masonry fronts source constrained, stone seat cap and thickness inferred. No bridge across unsupported long gaps.')
(R/'original-corridor-third-shrub-seating-fit-private.json').write_text(json.dumps(rec,indent=2));print('seat length',ss[-1]-ss[0],'bins',len(seg),'support',sum(q['records']for q in seg),'median held training offset',np.median([q['heldOutMedianOffsetM'] for q in seg]),'height',height.min(),height.max())
