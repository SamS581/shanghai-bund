"""Update only independently supported canopy envelopes on the fuller
shared tree asset. Preserve existing trunk center, yaw and base dimensions."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';D=json.load(open(p/'canopy477-envelope-fit.json'));rows=[]
for r in D['trees']:
 if not r['accepted']:continue
 o=bpy.data.objects.get(r['name']);assert o and o.instance_collection and o.instance_collection.name=='shared mature CC0 botanical geometry 475';s=np.array(o.scale);s[:2]*=r['candidateRadiusM']/r['oldRadiusM'];s[2]*=r['candidateHeightM']/r['oldHeightM'];o.scale=tuple(s);rows.append(r['name'])
rep={'appliedIndependentEnvelopeFits':len(rows),'limits':'Measured visible canopy envelope constrained by reserved depth maps. Full tree shape remains CC0 analog; actual novel-view validation next.'};(p/'canopy477-applied.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-477-measured-canopy-candidate.blend'))
