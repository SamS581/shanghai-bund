"""Join plane from coarse stereo supported by 2 reverse depth maps and
local semantic ground candidates. Camera-disjoint fit/reserve, all
TRAIN role. No held-out appearance colors. Keep actual confidence
statistics and avoid extending navigability solely from this fit."""
import numpy as np,cv2,json
from pathlib import Path
from scipy.optimize import least_squares
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-join-ground-1527';D.mkdir(exist_ok=True)
s=np.load(P/'west-join-depth-1517/sweep-cross-supported-private.npz');dep=s['depth'];C=s['C'];R=s['R'];n,H,W=dep.shape;theta=(np.arange(W)+.5)/W*2*np.pi;el=(.5-(np.arange(H)+.5)/H)*np.pi;th,e=np.meshgrid(theta,el);rays=np.stack([np.sin(th)*np.cos(e),np.sin(e),-np.cos(th)*np.cos(e)],-1)
pts=[];ids=[];counts=[]
for i in range(n):
 lab=cv2.imread(str(P/'west-join-masks-1519'/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(P/'west-join-masks-1519'/f'camera-{i:02d}-static.png'),0);lab=cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_NEAREST)>0
 q=C[i]+(rays@R[i].T)*dep[i,...,None];ok=(dep[i]>2)&(dep[i]<16)&m&(lab<2)&(q[...,1]>-4.2)&(q[...,1]<-.8)&(C[i,1]-q[...,1]>2.8)&(C[i,1]-q[...,1]<5.7)
 pts.extend(q[ok]);ids.extend([i]*int(ok.sum()));counts.append(int(ok.sum()))
xyz=np.array(pts);ids=np.array(ids);assert len(pts)>500
base=xyz[:,[0,2]].mean(0);A=np.c_[xyz[:,0]-base[0],xyz[:,2]-base[1],np.ones(len(xyz))];Y=xyz[:,1];reserve=ids%4==2;train=~reserve;rng=np.random.default_rng(1527);J=np.flatnonzero(train);best=None
for _ in range(1400):
 ix=rng.choice(J,3,replace=False);M=A[ix]; 
 if abs(np.linalg.det(M))<1:continue
 v=np.linalg.solve(M,Y[ix]);
 if abs(v[0])>.12 or abs(v[1])>.12:continue
 e=abs(A@v-Y);score=int(np.sum(train&(e<.17)))
 if best is None or score>best[0]:best=(score,v)
assert best
x=best[1];sel=train&(abs(A@x-Y)<.22);fit=least_squares(lambda v:(A[sel]@v-Y[sel]),x,loss='huber',f_scale=.07);v=fit.x
err=abs(A@v-Y)
def met(mask):
 E=err[mask];return {'count':int(mask.sum()),'medianM':float(np.median(E)),'within17cm':int(np.sum(E<.17)),'within17cmPct':float(np.mean(E<.17)*100),'medianY':float(np.median(Y[mask]))}
rep={'baseXZ':base.tolist(),'planeABC':v.tolist(),'planeFormula':'Y=a*(X-baseX)+b*(Z-baseZ)+c','groundCandidateCount':len(xyz),'candidateCountsByCamera':counts,'fitCameraCount':int(np.unique(ids[train]).size),'reservedCameraCount':int(np.unique(ids[reserve]).size),'fit':met(train),'reserve':met(reserve),'newReserve':met(reserve&(ids>=8)),'newTrain':met(train&(ids>=8)),'success':bool(fit.success),'limits':'Ground semantic candidates filtered from coarse photometric depth; camera-disjoint geometry reserve among original training role. Plane approximates sloped surface, not a survey. No final photo appearance or playable extension.'}
(D/'join-ground-1527-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(D/'join-ground-1527-private.npz',xyz=xyz,cameraIndex=ids,plane=v,baseXZ=base,eligible=err<.17);print(rep,flush=True)
