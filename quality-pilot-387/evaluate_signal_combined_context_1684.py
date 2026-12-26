"""Fixed region quality gate for actual full-resolution render. Reference
camera62/70 excluded from this new canopy mask fit. Prior source geometry
uses existing stereo and historical landmark datasets; not globally unseen.
"""
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
import numpy as np,json
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-existing-towers-1684'
rows=[]
for i,canopy,tower in [(65,(0,80,160,275),(490,0,850,195)),(70,(0,35,350,348),(505,0,890,200)),(62,(0,60,130,270),(455,0,850,200))]:
 p=O/f'source{i}-full.png'
 if not p.exists():continue
 paths=[J/'signal-west-native-facade-1674'/f'source{i}-west-photo-private.jpg',J/'signal-covered-facade-edge-1681'/f'source{i}-covered-edge.png',p]
 ims=[Image.open(x).convert('RGB') for x in paths];assert all(q.size==(900,600)for q in ims)
 a,b,c=[gaussian_filter(np.asarray(q,dtype=np.float32)/255,(1.2,1.2,0)) for q in ims]
 # Predefined feature boxes; compare whole image separately to catch regressions.
 row={'camera':i,'candidateReserve':i!=65}
 for name,box in [('canopy',canopy),('landmarkSkyline',tower),('wholeFrame',(0,0,900,600))]:
  x,y,X,Y=box;old=float(np.abs(a[y:Y,x:X]-b[y:Y,x:X]).mean());new=float(np.abs(a[y:Y,x:X]-c[y:Y,x:X]).mean());row[name]={'box':box,'priorMAE':old,'candidateMAE':new,'relativeImprovementPct':100*(old-new)/old}
 rows.append(row)
r={'evaluation':'Actual 900x600 same 10 sample setting, raw images gaussian 1.2px filtered equally; fixed bounding boxes chosen from reference imagery, whole frame separately. This combined trial evaluates physically modeled inferred trees and previously measured landmark geometry, not source image alignment alone.','rows':rows};(O/'combined-context-eval-public.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
