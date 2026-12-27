"""Bounded inferred interior crown completion, constrained to voxels
supported by at least five training silhouettes. Do not expand into
unsupported free space. Interior relative colors explicitly inferred."""
from pathlib import Path
import numpy as np,json
from scipy.ndimage import binary_closing
from scipy.spatial import cKDTree
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
h=np.load(O/'adjacent-roadside-crown-hull-private.npz');o=h['occupied'];c=h['counts'];fill=binary_closing(o,iterations=3)&(c>=5)&(~o);idx=np.argwhere(fill);p=h['xyz0']+idx*h['spacing'];np.savez_compressed(O/'adjacent-roadside-crown-fill-hull-private.npz',points=p,xyz0=h['xyz0'],shape=h['shape'],spacing=h['spacing'],counts=c,occupied=fill)
old=np.load(O/'adjacent-roadside-crown-relative-colors-private.npz');dist,j=cKDTree(old['points']).query(p,k=1);np.savez_compressed(O/'adjacent-roadside-crown-fill-relative-colors-private.npz',points=p,albedo=old['albedo'][j],observed=np.zeros(len(p),bool),nearestObservedDistanceM=dist)
out={'limits':'Bounded morphological interior completion from >=5 training silhouettes only; relative color inferred from nearest supported occupied voxel, not direct observation.','newVoxels':len(p),'spacingM':float(h['spacing']),'nearestOriginalVoxelDistanceM':np.quantile(dist,[.5,.9]).tolist(),'volumeM3':len(p)*float(h['spacing'])**3}
(O/'adjacent-roadside-crown-fill-hull-public.json').write_text(json.dumps(out,indent=2));print(out)
