"""Reversible integration of measured lower east facade patches.
Existing scene stays intact where no depth-checked source supports a texel.
Do not select until fully sorted actual WebGL holdouts validate."""
import json,os,shutil
from pathlib import Path
base=Path('upper-browser-328/candidate');dst=Path('east-browser-333');src=Path('east-facade-projection-332')
for name in ('baseline','candidate'):
 fs=dst/name/'Full-scene';fs.mkdir(parents=True,exist_ok=True)
 for p in (base/'Full-scene').iterdir():
  if p.is_file() and not (fs/p.name).exists():os.link(p,fs/p.name)
 shutil.copyfile('bund-progress/dist-quality/Bund-quality-viewer.html',dst/name/'Bund-quality-viewer.html')
 if name=='candidate':
  m=json.load(open(fs/'scene-manifest.json'));m['version']='0.333-candidate'
  projection=json.load(open(src/'projection.json'));file='east-facades-dusk-332.bin'
  m['eastFacadeLandmarks']={'file':file,'mode':'dusk','modes':['dusk'],'default':True,'requireProjection':True,'projection':projection}
  (fs/'scene-manifest.json').unlink();(fs/'scene-manifest.json').write_text(json.dumps(m,separators=(',',':')))
  for p in [file]+[r[k] for r in projection['sources'] for k in ('colorFile','depthFile')]:
   shutil.copyfile(src/p,fs/p)
 print(name,len(list(fs.iterdir())))
