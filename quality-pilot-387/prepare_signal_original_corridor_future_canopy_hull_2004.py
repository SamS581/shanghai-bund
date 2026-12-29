"""A bounded dense foliage envelope from independently supported source
cells. Unlike a point-spray, a local closure connects nearby evidence.
No extrapolation beyond 1.20 m of a source cell; the envelope is inferred,
not an exact tree scan. Existing explicitly modeled leaves are retained."""
import numpy as np,json
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=np.load(R/'original-corridor-future-canopy-colored-voxels-private.npz');good=(D['lateral']<26)&(D['heightAboveSourceCamera']>.5);p=D['world'][good];rgb=D['color'][good];valid=D['supported'][good];resolution=.32;ori=np.floor(p.min(0)/resolution)*resolution-1.0;M=np.ceil((p.max(0)+1.0-ori)/resolution).astype(int)+1;ix=np.round((p-ori)/resolution).astype(int);occ=np.zeros(M,bool);occ[tuple(ix.T)]=True;distance=ndimage.distance_transform_edt(~occ)*resolution
# Dilation connects close samples; closing only short gaps; avoid thin isolated dots.
r=distance<.60;S=ndimage.generate_binary_structure(3,2);r=ndimage.binary_closing(r,structure=ndimage.iterate_structure(S,2))&(distance<1.0)
lab,n=ndimage.label(r);sizes=np.bincount(lab.ravel());sizes[0]=0;r&=sizes[lab]>=18
field=ndimage.gaussian_filter(r.astype(np.float32),.85);v,f,n,values=marching_cubes(field,level=.43,spacing=(resolution,)*3,allow_degenerate=False);v+=ori
tr=cKDTree(p[valid]);dst,nearest=tr.query(v,k=4);rgb0=rgb[valid].astype(float);w=1/(.045+dst)**2;color=np.sum(rgb0[nearest]*w[:,:,None],axis=1)/w.sum(1)[:,None]
# Vertex distance is a strict audit on inferred occupied region.
d0=cKDTree(p).query(v)[0]
# Preserve only triangles whose every vertex stays within the stated bound.
# Quantization and smoothing can otherwise make tiny extrapolated islands.
validFace=np.all(d0[f]<1.20,axis=1);f=f[validFace];used=np.unique(f);remap=np.full(len(v),-1,np.int32);remap[used]=np.arange(len(used));f=remap[f];v=v[used];color=color[used];d0=d0[used];assert len(f)>100 and np.max(d0)<1.20

np.savez_compressed(R/'original-corridor-future-canopy-hull-private.npz',world=v.astype(np.float32),faces=f.astype(np.int32),color=np.round(color).astype(np.uint8),nearestSourceM=d0.astype(np.float32))
out=dict(sourceCells=len(p),vertexCount=len(v),faceCount=len(f),maximumInferredNearestSourceDistanceM=float(d0.max()),medianNearestSourceDistanceM=float(np.median(d0)),resolutionM=resolution,rejectedBeyondBoundTriangles=int((~validFace).sum()),limits='Continuous approximate foliage hull of short-range source-supported cells. Surface color nearest corroborated observations; branches, interior, and individual leaves inferred. Actual holdout render required.')
(R/'original-corridor-future-canopy-hull-metrics-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
