"""Infer a conservative physical trunk attachment beneath observed low
vegetation clusters. Low-depth peaks are measured support, individual trunk
cross-section, root location and branch connections modeled. Do not create
a tree in front of the source-visible open plaza parapet."""
import numpy as np,json
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.spatial import cKDTree
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-third-landward-source-points-private.npz');p=D['world'];h=D['heightFromDeckEdge'];lat=D['lateralFromDeckEdge'];v=D['view'];k=D['label'];s=D['station'];m=(k==8)&(lat>5.5)&(lat<14)&(h>-.5)&(h<2.7);p=p[m];vv=v[m];hh=h[m];ss=s[m];la=lat[m];ori=np.floor(p[:,:2].min(0));step=.4;ix=np.floor((p[:,:2]-ori)/step).astype(int);K,ind,count=np.unique(ix,axis=0,return_inverse=True,return_counts=True);nc=np.bincount(np.unique(np.c_[ind,vv],axis=0)[:,0],minlength=len(K));a=np.zeros(tuple(K.max(0)+1));a[tuple(K.T)]=np.where(nc>=3,count,0);f=gaussian_filter(a,1.2);peaks=np.argwhere((f==maximum_filter(f,size=11))&(f>1.6));W=json.load(open(R/'original-corridor-third-wall-fit-private.json'));wallSt=np.array([q['station'] for q in W['records']]);wallOff=np.array([q['offsetM']for q in W['records']]);C=np.load(R/'original-corridor-third-canopy-colored-voxels-private.npz')['world'];out=[]
for q in peaks:
 x=ori+(q+.5)*step;n=np.linalg.norm(p[:,:2]-x,axis=1)<.9
 if n.sum()<35 or len(set(vv[n]))<5:continue
 st=float(np.median(ss[n]));offset=float(np.median(la[n]))
 if 183.5<st<223 and offset<np.interp(st,wallSt,wallOff)+.22:continue
 center=np.median(p[n],axis=0);near=np.linalg.norm(C[:,:2]-center[:2],axis=1);g=C[(near<3.5)&(C[:,2]>center[2]+.75)&(C[:,2]<center[2]+4.2)]
 if len(g)<15:continue
 # choose radial endpoints from actual crown points in up to three angular bins
 d=g-center;theta=np.arctan2(d[:,1],d[:,0]);ends=[]
 for j in range(3):
  m=(theta>=-np.pi+j*2*np.pi/3)&(theta<-np.pi+(j+1)*2*np.pi/3)
  if m.sum()>6:ends.append(np.median(g[m],axis=0).tolist())
 if len(ends)>=2:out.append(dict(sourcePeak=center.tolist(),station=st,offsetM=offset,sourcePoints=int(n.sum()),distinctTrainingViews=len(set(vv[n])),branchEndpoints=ends))
(R/'original-corridor-third-trunk-constraints-private.json').write_text(json.dumps(dict(trunks=out,limits='Anchor near measured low vegetation clusters behind visible wall; exact roots/trunk radii/branches are modeled and ground raycast not source survey.'),indent=2));print('trunk candidates',len(out),'supported points',sum(q['sourcePoints']for q in out))
