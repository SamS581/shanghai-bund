"""Remove an overlapping previously verified landmark from the experimental
distant surface using a training-photo semantic exclusion. Keep its original
physical geometry; no reserve imagery used to fit its shape."""
import json,numpy as np
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=json.load(open(R/'northern-wide-multiview-contiguous-mesh-private.json'))
X=np.asarray(D['uv']);F=np.asarray(D['faces']);ex=json.load(open(R/'northern-contiguous-landmark-exclusion-private.json'))
keep=np.ones(len(F),bool)
for b in ex['ranges']:
 x=X[F,0]*1500
 keep &= ~((x.max(1)>=b['start'])&(x.min(1)<=b['end']))
D['landmarkExcludedFaces']=int((~keep).sum());D['faces']=F[keep].tolist();D['supportedPolygonCount']=len(D['faces']);D['limits']+=' Existing landmark retained; overlapping experimental facade triangles removed based on training view.'
(R/'northern-wide-multiview-landmark-mesh-private.json').write_text(json.dumps(D,separators=(',',':')))
print('excluded',D['landmarkExcludedFaces'],'retained',D['supportedPolygonCount'])
