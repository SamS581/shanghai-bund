"""Fit only the localized source-supported lower-street cluster. Do not
extrapolate across the empty rest of the shoreline. Per-camera reserved
training groups guide surface-depth validation."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree,ConvexHull
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-lower-street-supported-private.npz');V=D['world'];A=[];ss=[]
for file in ('original-corridor-refined-deck-private.json','original-corridor-next-refined-deck-private.json'):
 D0=json.loads((R/file).read_text());q=np.asarray(D0['vertices']).reshape(-1,31,3);A.append(q);ss.extend(np.linspace(D0['stationStart'],D0['stationEnd'],len(q)))
X=np.concatenate(A);C=X[:,15,:];L=X[:,-1,:]-C;L[:,2]=0;L/=np.linalg.norm(L,axis=1)[:,None]
dist,ix=cKDTree(C[:,:2]).query(V[:,:2]);offset=np.sum((V[:,:2]-C[ix,:2])*L[ix,:2],axis=1);dz=V[:,2]-C[ix,2];st=np.asarray(ss)[ix]
m=(offset>27)&(offset<65)&(dz<-2)&(dz>-6)&(dist<75)&(st<43);V=V[m];views=D['view'][m]
o=np.median(V[:,:2],0);xy=V[:,:2]-o;X=np.c_[xy,np.ones(len(xy))];z=V[:,2]
rng=np.random.default_rng(1209);rows=np.unique(views);held=rows[::4];m0=~np.isin(views,held);assert len(rows)>=6
def fit(m):
 q0=np.linalg.lstsq(X[m],z[m],rcond=None)[0];return least_squares(lambda q:X[m]@q-z[m],q0,loss='soft_l1',f_scale=.25).x
q=fit(m0);eh=np.abs(X[~m0]@q-z[~m0]);e0=np.abs(z[~m0]-np.median(z[m0]));rec=dict(points=len(V),trainingViews=len(rows),reservedTrainingViews=len(held),reservedPoints=int((~m0).sum()),priorMedianM=float(np.median(e0)),priorP90M=float(np.percentile(e0,90)),constantTrainingHeightM=float(np.median(z[m0])),fitMedianM=float(np.median(eh)),fitP90M=float(np.percentile(eh,90)),slope=float(np.linalg.norm(q[:2])))
P=fit(np.ones(len(z),bool));res=np.abs(X@P-z);ok=res<.55;hull=ConvexHull(V[ok,:2]);verts=V[ok,:2][hull.vertices]
rec.update(fitInlierPoints=int(ok.sum()),boundedHullAreaM2=float(hull.volume),plane=P.tolist(),origin=o.tolist(),hull=verts.tolist(),selected=bool(np.median(eh)<.9*np.median(e0) and np.median(eh)<.45 and np.linalg.norm(q[:2])<.20 and hull.volume>20),limits='Small lower road/sidewalk cluster only; training-camera groups reserved for depth check. No whole-route lower-ground support.')
(R/'original-corridor-lower-street-fit-private.json').write_text(json.dumps(rec,indent=2));print({k:v for k,v in rec.items() if k not in ('plane','origin','hull')},flush=True)
