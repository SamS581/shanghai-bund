"""Native source-only fabric patch, physically tiled world-space fallback
for source pixels obscured by vegetation or excluded from depth gate.
Mirror seam for continuous repeat; preserve actual source projector where
valid and existing physical construction seam geometry."""
from PIL import Image
from pathlib import Path
import numpy as np,json
from scipy.ndimage import gaussian_filter
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-covered-cloth-1682';O.mkdir(exist_ok=True);S=J/'signal-west-native-facade-1674';a=np.asarray(Image.open(S/'source65-west-architecture-alpha-private.png').convert('RGB')).astype(float)
# Predeclared unobstructed cloth patch in 900x600 source65 coordinates.
c=a[16:164,24:260];med=np.median(c.reshape(-1,3),0)
# Suppress broad vertical illumination gradient, retain folds and real
# fabric grain rather than transplanting dark tree silhouettes.
low=gaussian_filter(c,sigma=(25,25,0));patch=np.clip(med+(c-low)*1.0+(low-med)*.35,0,255)
patch=np.uint8(patch+.5);tile=np.concatenate((patch,patch[:,::-1]),axis=1);tile=np.concatenate((tile,tile[::-1]),axis=0)
Image.fromarray(tile).save(O/'actual-cloth-source65-tile-private.png')
r={'sourceCamera':65,'nativeCropXYXY':[24,16,260,164],'nativeCropPixels':[236,148],'sourceMedianRGB':med.tolist(),'mirroredTilePixels':[tile.shape[1],tile.shape[0]],'approximateTileWidthXM':18,'approximateTileHeightM':12,'limits':'Source-derived fabric radiance patch, mild low-frequency normalization and mirrored repeat. Represents opaque inferred fallback on the existing actual modeled wall, not exact fold locations; original depth-gated source on covered pixels kept.'}
(O/'cloth-fallback-public.json').write_text(json.dumps(r,indent=2));print(r)
