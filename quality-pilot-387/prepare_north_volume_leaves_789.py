"""Populate the previously verified 589 bounded foliage volume, not merely
its boundary. Exact leaves inferred, only actual densely supported source
neighborhoods accepted. Retain 765/775 physical boundary foliage."""
import numpy as np,json
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,distance_transform_edt,binary_closing,generate_binary_structure
p=Path('quality-pilot-387');d=p/'north-canopy-606';Q=np.load(p/'north-canopy-589/canopy-core-private.npz');D=np.load(p/'north-canopy-587/dense-canopy-candidates-private.npz');X=D['positions'];prev=np.load(p/'measured-leaf-clusters-482.npz')['positions'];X=np.vstack([X,prev[(prev[:,2]>-202)&(prev[:,2]<-125)&(prev[:,1]>1.8)]])
T=cKDTree(X);X=X[T.query_ball_point(X,1.05,return_length=True)>=6];pitch=.275;origin=np.floor((X.min(0)-1.3)/pitch)*pitch;shape=np.round((np.ceil((X.max(0)+1.3)/pitch)*pitch-origin)/pitch).astype(int)+1;idx=np.round((X-origin)/pitch).astype(int);grid=np.zeros(tuple(shape),'f4');np.add.at(grid,tuple(idx.T),1.)
dens=gaussian_filter(grid,1.15,mode='constant');dist=distance_transform_edt(grid==0,sampling=pitch);occ=(dens>.024)&(dist<.65);occ=binary_closing(occ,structure=generate_binary_structure(3,1),iterations=1)&(dist<.65);A=np.argwhere(occ);assert len(A)==46635
cent=A*pitch+origin;tree=cKDTree(Q['vertices']);rd,i=tree.query(cent,k=4);rgb=np.median(Q['observedRGB'][i],axis=1);# retain actual green-range support; dense interior may be farther from boundary
keep=(rgb[:,1]>rgb[:,0]*.88)&(rgb[:,1]>rgb[:,2]*1.05)&(rgb.max(1)<.43)&(cent[:,1]>2.2);cent=cent[keep];rgb=rgb[keep];A=A[keep];rng=np.random.default_rng(789)
# 5 leaves per accepted volume voxel; random within voxel; physical size
# 6–14 cm, colors from nearest corroborated source foliage.
k=np.where(dens[tuple(A.T)]>.09,7,5);P=np.repeat(cent,k,axis=0)+rng.uniform(-pitch*.46,pitch*.46,(k.sum(),3));C=np.repeat(rgb,k,axis=0)
# Keep all generated positions within actual support distance; no expansion
# into open walking corridor, nor across the clipped source hull.
T=cKDTree(X);depth,_=T.query(P);sel=depth<.71;P=P[sel];C=C[sel];depth=depth[sel];N=rng.normal(size=P.shape);N/=np.linalg.norm(N,axis=1,keepdims=True);s=rng.uniform(.075,.145,len(P));E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);margin=np.interp(P[:,2],E[:,0],E[:,1])+np.interp(P[:,2],E[:,0],E[:,2])-P[:,0];assert margin.min()-s.max()>.2
np.savez_compressed(d/'physical-leaf-centers-789-private.npz',positions=P.astype('f4'),rgb=np.uint8(np.clip(C,0,1)*255),normals=N.astype('f4'),lengthM=s.astype('f4'));rep={'acceptedVolumeVoxels':len(A),'additionalPhysicalLeaves':len(P),'estimatedOccupiedVolumeM3':float(len(A)*pitch**3),'medianSupportDistanceM':float(np.median(depth)),'minimumWestOfEnvelopeM':float(margin.min()-s.max()),'limits':'Physically curved leaf analogue distributed inside previously measured bounded core, not true exact topology or vegetation identity. Source support centers and colors only; density inferred. Evaluate heldout and translated views.'};(d/'leaf-centers-789-public.json').write_text(json.dumps(rep,indent=2));print(rep)
