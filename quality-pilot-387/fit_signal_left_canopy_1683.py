"""Infer roadside crown envelopes using existing calibrated masks and stereo.
No target holdout mask used in fitting. Geometry already present is excluded.
"""
import numpy as np,json
from scipy.spatial import cKDTree
from scipy.ndimage import label,binary_closing,binary_opening
from pathlib import Path
from PIL import Image
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-left-canopy-1683';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];R=D['R']
a=np.load(J/'west-full-static-stereo-1586/west-stereo-1586-private.npz');x=a['xyz'];m=(a['label']==8)&(x[:,0]>148)&(x[:,0]<198)&(x[:,1]>.5)&(x[:,1]<24)&(x[:,2]>567)&(x[:,2]<620);q=x[m];qc=a['rgb'][m]
step=.55;P=np.stack(np.meshgrid(np.arange(148,198,step),np.arange(1.2,23,step),np.arange(567,620,step),indexing='ij'),-1);shape=P.shape[:3];P=P.reshape(-1,3).astype('f4')
d,ix=cKDTree(q).query(P);valid=d<2.35;support=np.zeros(len(P),np.uint8);I=np.flatnonzero(valid);pv=P[I]
train=[65,66,67,68,69,71,72,73]
for i in train:
 loc=(pv-C[i])@R[i];loc/=np.linalg.norm(loc,axis=1,keepdims=True);theta=np.arctan2(loc[:,0],-loc[:,2])%(2*np.pi);el=np.arcsin(np.clip(loc[:,1],-1,1));lab=np.asarray(Image.open(J/'west-full-masks-1564'/f'camera-{i:02d}-labels.png'));h,w=lab.shape;v=lab[np.clip(np.rint((.5-el/np.pi)*h-.5).astype(int),0,h-1),np.rint(theta/(2*np.pi)*w-.5).astype(int)%w];support[I]+=v==8
mask=(valid&(support>=5)).reshape(shape);mask=binary_closing(mask,structure=np.ones((2,2,2)));lab,n=label(mask);counts=np.bincount(lab.ravel());keep=counts>=20;keep[0]=False;mask=keep[lab].ravel()&valid&(support>=4)
old=np.load(J/'signal-mature-roadside-canopies-1675/mature-crown-stereo-constrained-private.npz')['V'];mask &= cKDTree(old).query(P)[0]>.85
idx=np.flatnonzero(mask);V=P[idx];rgb=np.clip(qc[ix[idx]]*255,8,180)
np.savez_compressed(O/'left-canopy-private.npz',V=V,RGB=rgb,support=support[idx],measurementDistanceM=d[idx],pitch=step)
r={'trainMaskCameras':train,'reserveMaskCamera':70,'rawCrossSupportedVegetationPoints':len(q),'canopyVoxels':len(V),'medianMaskSupport':float(np.median(support[idx])),'medianDistanceToMeasuredVegetationM':float(np.median(d[idx])),'inferenceLimits':'Existing static stereo data plus corroborating vegetation masks. Existing stereo source network is not re-fitted; reserve70 withheld from new mask fitting only. Unseen leaf orientation, individual trunks and crown volume inferred; no photo billboard.','bounds':[V.min(0).tolist(),V.max(0).tolist()]}
(O/'left-canopy-public.json').write_text(json.dumps(r,indent=2));print(r)
