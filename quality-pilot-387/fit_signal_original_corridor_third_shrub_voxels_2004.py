"""Cross-camera qualified foliage surface cells for the third region.
Do not fill vegetation gaps or infer trees from one source frame. Distinct
source-camera support is measured; actual leaf geometry and inner volume
remain unobserved, and later visual validation is required."""
import numpy as np,json
from pathlib import Path
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-third-landward-source-points-private.npz');V=D['world'];s=D['station'];y=D['lateralFromDeckEdge'];h=D['heightFromDeckEdge'];view=D['view'];m=(D['label']==8)&(h>.25)&(h<2.3)&(y>.6)&(y<5.5)&((s<183.2)|(s>226.0))
V=V[m];view=view[m];s=s[m];step=.18;keys=np.floor(V/step).astype(np.int32);U,ix,count=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
# Count distinct view IDs per voxel rather than treating raw points as
# independent geometry.
pair=np.unique(np.c_[ix,view],axis=0);nviews=np.bincount(pair[:,0],minlength=len(U));ok=(count>=6)&(nviews>=3)
center=np.column_stack([np.bincount(ix,weights=V[:,k],minlength=len(U))/count for k in range(3)])
# remove unconnected noise (at least two nearby corroborated cells)
q=center[ok];nn=cKDTree(q).query_ball_point(q,.45,return_length=True);ids=np.flatnonzero(ok)[nn>=3];q=center[ids]
# A leaf surface point cloud is not a tree volume. Retain these physical
# positions and confidence for later thin leaf-cluster geometry.
out=dict(rawVegetationRecords=len(V),qualifiedCellsBeforeNeighbor=int(ok.sum()),corroboratedCells=len(ids),voxelSizeM=step,qualifiedPointRecords=int(count[ids].sum()),medianDistinctViews=float(np.median(nviews[ids])),limits='Surface vegetation cells qualified by three source training cameras, local neighbor support. No complete individual tree scans or branch interior geometry.')
np.savez_compressed(R/'original-corridor-third-shrub-voxels-private.npz',world=q,count=count[ids],distinctViews=nviews[ids],grid=U[ids]);(R/'original-corridor-third-shrub-voxel-metrics-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
