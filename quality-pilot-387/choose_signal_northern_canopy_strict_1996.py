"""Second fixed training-only criterion: prefer the smallest compression
that removes nearly all clear conflicts, while retaining observed darker
canopy support. Freeze before independent renders are reviewed."""
import json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';d=json.loads((R/'northern-canopy-height-fit-public.json').read_text())['trees'];q=json.loads((R/'northern-canopy-height-fit-private.json').read_text())
report={}
for n,v in d.items():
 old=v['prior'];scale=1.
 if old['multiConflictFrac']>.012:
  for s in [.95,.9,.85,.8,.75,.7,.65,.6,.55,.5]:
   a=v['allTrials'][str(s)]
   if a['multiConflictFrac']<=.009 and a['supportedDarkFrac']>=old['supportedDarkFrac']*.95:
    scale=s;break
 q[n]['scale']=scale;report[n]={'scale':scale,'prior':old,'candidate':v['allTrials'][str(scale)]}
(R/'northern-canopy-height-fit-strict-private.json').write_text(json.dumps(q,indent=2))
(R/'northern-canopy-height-fit-strict-public.json').write_text(json.dumps({'limits':'Fixed training-only alternate criterion, independent images unseen at selection.','trees':report},indent=2));print({n:v['scale']for n,v in report.items()})
