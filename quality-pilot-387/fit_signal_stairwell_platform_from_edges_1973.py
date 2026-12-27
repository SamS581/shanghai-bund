"""Approximate upper platform from independently measured near/far guards,
and the actual visible lower curb edge in three training cameras. Inferred
foot-to-floor offsets explicitly separated; no final reserve fit."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
O=Path('journey-expansion-1493/signal-near-rail-1967');f=json.load(open(O/'wall-detail-camera-frames-private.json'));Far=np.load(O/'stairwell-far-guard-fit-private.npz');F=Far['foot'][Far['qualified']];near=np.load(O/'stairwall-guard-post-triangulated-private.npz')['foot'][:5];c=near.mean(0);axis=np.mean(np.diff(near,axis=0),axis=0);axis[1]=0;axis/=np.linalg.norm(axis);n=np.array([axis[2],0,-axis[0]])
obs={67:[225.8,232.7,240,247.6],68:[228.2,240.5,253.4,266],69:[225,238,253,266]}
def proj(i,P):
 q=f[str(i)];v=(P-np.array(q['C']))@np.array(q['frame']).T;return (v[:,:2]/v[:,2,None]*q['F']+[q['W']/2,q['H']/2])*.5
def err(x):
 P=F.copy();P[:,1]-=x[0];return np.r_[tuple(proj(i,P)[:,1]-obs[i] for i in obs)].ravel()
h=least_squares(err,[.25],bounds=(.05,.5),loss='soft_l1',f_scale=2).x[0]
P=np.r_[near.copy(),F.copy()];P[:5,1]-=.04;P[5:,1]-=h;B=np.c_[(P-c)@axis,(P-c)@n,np.ones(len(P))];q=least_squares(lambda p:B@p-P[:,1],[0,0,-2.85],loss='soft_l1',f_scale=.065).x;res=B@q-P[:,1]
r={'curbHeightM':float(h),'curbEdgeMedianResidualPx':float(np.median(abs(err([h])))),'nearFootGroundOffsetM':.04,'farFootToGroundOffsetM':float(h),'planeAlongCrossHeight':q.tolist(),'medianPlaneResidualM':float(np.median(abs(res))),'outlierResidualM':float(abs(res).max()),'limits':'Curb height inferred from three photo lower-edge annotations; near foot offset estimated. Robust surface estimate is not yet confirmed by direct dense pavement stereo. Build and validate complete structural cell before selecting.'}
print(r);(O/'stairwell-platform-edge-plane-public.json').write_text(json.dumps(r,indent=2));np.savez_compressed(O/'stairwell-platform-edge-plane-private.npz',origin=c,along=axis,normal=n,fit=q,feetGround=P,residual=res)
