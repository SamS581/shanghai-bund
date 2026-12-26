"""Verify downward surface support for new *unselected* discrete walkway meshes."""
from pathlib import Path
import json,numpy as np
P=Path(__file__).resolve().parent
def check(mesh,q,expected,mat):
 d=np.load(mesh);v=d['vertices'];f=d['triangles'][d['material_ids']==mat];t=v[f]
 # Project each triangle into horizontal xz. Only surface top material tested.
 A=t[:,0][:,[0,2]];U=t[:,1][:,[0,2]]-A;V=t[:,2][:,[0,2]]-A
 det=U[:,0]*V[:,1]-U[:,1]*V[:,0]
 good=abs(det)>1e-8
 A=A[good];U=U[good];V=V[good];det=det[good];t=t[good]
 found=[]
 for p,e in zip(q,expected):
  T=p-A;u=(T[:,0]*V[:,1]-T[:,1]*V[:,0])/det;v=(U[:,0]*T[:,1]-U[:,1]*T[:,0])/det
  hit=(u>=-1e-5)&(v>=-1e-5)&(u+v<=1+1e-5)
  if not hit.any():found.append(None);continue
  yy=t[:,0,1]+u*(t[:,1,1]-t[:,0,1])+v*(t[:,2,1]-t[:,0,1])
  found.append(float(np.min(np.abs(yy[hit]-e))))
 ok=np.array([x is not None for x in found]);err=np.array([x for x in found if x is not None])
 return dict(sampleCount=len(q),surfaceHitCount=int(ok.sum()),medianAbsHeightErrorM=float(np.median(err)),maxAbsHeightErrorM=float(err.max()),within1cmCount=int(np.sum(err<.01)))
def interp(t,a,s):return np.interp(t,a,s)
def centerline(data,t,lat):
 q=np.column_stack([interp(t,data['station'],data['xz'][:,j])for j in range(2)])
 n=np.gradient(q,axis=0);n/=np.linalg.norm(n,axis=1)[:,None];n=np.column_stack([-n[:,1],n[:,0]])
 return q+n*lat
S=np.load(P/'north-48m-stepped-centerline.npz');t=np.concatenate([np.linspace(a+.02,b-.02,8)for a,b in zip(S['stepBreaks'][:-1],S['stepBreaks'][1:])])
h=S['stepTopY'][np.searchsorted(S['stepBreaks'],t,side='right')-1];sr=[check(P/'north-48m-stepped-source-constrained-unselected.npz',centerline(S,t,lat),h,11)for lat in [-.75,0,.75]]
R=np.load(P/'roof-94m-level-hypothesis-centerline.npz');t=np.linspace(.02,float(R['meshEndStation'])-.02,450);h=np.full(len(t),float(R['provisionalY'][0]));rr=[check(P/'roof-94m-level-hypothesis-unselected.npz',centerline(R,t,lat),h,1)for lat in [-.6,0,.6]]
# Conservative horizontal overlap screen for roof endpoint; path meshes not now integrated.
A=np.load(P.parent/'engineering-profile-variant/centerline-private-reference.npz')
q=R['xz'][R['station']<=R['meshEndStation']+1e-6];s=R['station'][R['station']<=R['meshEndStation']+1e-6]
d=np.linalg.norm(q[:,None]-A['xz'][None,:],axis=-1);dy=np.abs(R['provisionalY'][0]-A['Y'])
close=(d<(A['width'][None,:]/2+1))&(dy[None,:]<2.5)
ix=np.argwhere(close)
out=dict(status='actual triangle support only; grade and access unverified',steppedLateralOffsetsM=[-.75,0,.75],steppedResults=sr,roofLateralOffsetsM=[-.6,0,.6],roofResults=rr,roofMainConservativeOverlapPairs=int(close.sum()),roofMainPotentialConflictsStationsM=[[float(s[i]),float(A['station'][j])]for i,j in ix],limitations='Guard openings and physical structure still unverified. Conservative radial screen finds possible overlap near roof strip termination; no conclusion of collision or continuous route. Keep both candidates unselected.')
(P/'roof-steps-surface-validation-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
