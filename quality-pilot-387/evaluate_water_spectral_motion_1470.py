"""Same-camera actual render comparison at three inferred spectral wave
times. Fixed image-space river rectangles avoid architecture and near
rail, compare changes inside/outside water for a movement diagnostic.
No matched source sequence or actual velocity claim."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/metric-river-motion-1470-actual');rows=[];proof=Image.new('RGB',(2304,1060),'#222');g=ImageDraw.Draw(proof)
for j,k in enumerate(('north-eye-day','south-eye-night')):
 a=[Image.open(p/v/(k+'-oidn.png')).convert('RGB')for v in ('phase0','phase1','phase2')];A=[np.asarray(x,'f4')/255 for x in a];h,w=A[0].shape[:2];# predeclared conservative river strip from earlier exact eye renders
 box=(200,345,520,358)if k.startswith('north') else (130,344,520,370);x0,y0,x1,y1=box
 # These small ROIs are descriptive, not perfect segmentation. Upper
 # skyline region explicitly separate from water, verify stability.
 water=[float(abs(A[0][y0:y1,x0:x1]-v[y0:y1,x0:x1]).mean())for v in A[1:]];sky=[float(abs(A[0][:int(h*.22)]-v[:int(h*.22)]).mean())for v in A[1:]];rows.append({'case':k,'actualThreeTimePhases':[0.,.35,.70],'fixedWaterROI':box,'waterMeanAbsRGBChanges':water,'upperFrameMeanAbsRGBChanges':sky})
 for i,v in enumerate(a):proof.paste(v,(i*768,j*530));g.text((i*768+4,j*530+512),f'{k}: actual phase {i}',fill='white')
rep={'rows':rows,'limits':'Actual same camera, same physical scene, only computed water phase changes. Fixed water strip approximate. No matching native motion sequence, no user motion or realtime renderer claim.'};(p/'evaluation-1470-public.json').write_text(json.dumps(rep,indent=2));proof.save(p/'actual-water-motion-1470-private.jpg',quality=94);print(rep,flush=True)
