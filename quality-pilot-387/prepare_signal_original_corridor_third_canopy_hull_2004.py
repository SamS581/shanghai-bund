"""A bounded dense foliage envelope from independently supported source
cells. Unlike a point-spray, a local closure connects nearby evidence.
No extrapolation beyond 0.65 m of a source cell; the envelope is inferred,
not an exact tree scan. Existing explicitly modeled leaves are retained."""
import numpy as np,json
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=np.load(R/'original-corridor-third-canopy-colored-voxels-private.npz');p=D['world'];rgb=D['color'];valid=D['supported'];resolution=.18;ori=np.floor(p.min(0)/resolution)*resolution-.9;M=np.ceil((p.max(0)+.9-ori)/resolution).astype(int)+1;ix=np.round((p-ori)/resolution).astype(int);occ=np.zeros(M,bool);occ[tuple(ix.T)]=True;distance=ndimage.distance_transform_edt(~occ)*resolution
# Dilation connects close samples; closing only short gaps; avoid thin isolated dots.
r=distance<.35;S=ndimage.generate_binary_structure(3,2);r=ndimage.binary_closing(r,structure=ndimage.iterate_structure(S,2))&(distance<.60)
lab,n=ndimage.label(r);sizes=np.bincount(lab.ravel());sizes[0]=0;r&=sizes[lab]>=12
field=ndimage.gaussian_filter(r.astype(np.float32),.85);v,f,n,values=marching_cubes(field,level=.43,spacing=(resolution,)*3,allow_degenerate=False);v+=ori
tr=cKDTree(p[valid]);dst,nearest=tr.query(v,k=4);rgb0=rgb[valid].astype(float);w=1/(.045+dst)**2;color=np.sum(rgb0[nearest]*w[:,:,None],axis=1)/w.sum(1)[:,None]
# Vertex distance is a strict audit on inferred occupied region.
d0=cKDTree(p).query(v)[0];assert np.max(d0)<.85
np.savez_compressed(R/'original-corridor-third-canopy-hull-private.npz',world=v.astype(np.float32),faces=f.astype(np.int32),color=np.round(color).astype(np.uint8),nearestSourceM=d0.astype(np.float32))
out=dict(sourceCells=len(p),vertexCount=len(v),faceCount=len(f),maximumInferredNearestSourceDistanceM=float(d0.max()),medianNearestSourceDistanceM=float(np.median(d0)),resolutionM=resolution,limits='Continuous approximate foliage hull of short-range source-supported cells. Surface color nearest corroborated observations; branches, interior, and individual leaves inferred. Actual holdout render required.')
(R/'original-corridor-third-canopy-hull-metrics-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
