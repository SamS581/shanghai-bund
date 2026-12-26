"""Bounded inferred lower crown continuation below stereo-constrained
mature foliage where 3+ source masks corroborate. Not reconstructed depth."""
import numpy as np,json
from pathlib import Path
from scipy.spatial import cKDTree
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-mature-roadside-canopies-1675';b=np.load(O/'mature-crown-hull-private.npz');a=np.load(O/'mature-crown-stereo-constrained-private.npz');P=b['V'];Q=a['V'];dd,ix=cKDTree(Q[:,[0,2]]).query(P[:,[0,2]],k=8);delta=Q[ix,1]-P[:,1,None];valid=((dd<1.4)&(delta>=0)&(delta<=4.2)).any(1);existing=cKDTree(Q).query(P)[0]<.1;add=valid&(~existing)&(b['support']>=3)&(P[:,1]>.8)&(P[:,0]<178)
np.savez_compressed(O/'mature-crown-bounded-lower-candidate-private.npz',V=P[add],RGB=b['RGB'][add],support=b['support'][add],pitch=b['pitch']);r={'boundedLowerCandidateVoxels':int(add.sum()),'horizontalDistanceToStereoAnchoredVoxelsMaxM':1.4,'verticalBelowAnchorMaxM':4.2,'minCameraSupport':3,'limits':'Downward canopy completion inferred, not measured. Source visual hull only allowed immediately below and within 1.4m of a stereo-bounded crown.'};(O/'mature-crown-bounded-lower-candidate-public.json').write_text(json.dumps(r,indent=2))
