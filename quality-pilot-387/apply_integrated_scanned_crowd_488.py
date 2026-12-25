"""Replace prior generic CC0 synthetic visitors with actual consented
CC BY 4.0 photogrammetry assets, preserving anonymous simulated crowd positions.
Static poses; visitor appearance not tied to actual Shanghai people."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';D=json.load(open(p/'hsrd-481-template-report.json'));f=p/'hsrd-481-templates-private.blend';wanted=[q['collection'] for q in D['templates']]
with bpy.data.libraries.load(str(f),link=False) as (a,b):assert all(n in a.collections for n in wanted);b.collections=wanted
cs={q['id']:bpy.data.collections[q['collection']] for q in D['templates']};old=sorted([o for o in bpy.data.objects if o.name.startswith('crowd CC0') and o.instance_collection],key=lambda o:o.name);assert len(old)>100
rng=np.random.default_rng(481);walk=['HSR0015-Body-015','HSR0081-Body-004','HSR0112-Body-044','HSR0161-Body-006'];stand=list(cs);counts={n:0 for n in cs};rows=[]
for o in old:
 # Existing route yaw and position are preserved; old class chooses static
 # walking versus standing pose, not a claim of actual movement.
 ids=walk if 'walking' in o.name else stand;id=ids[int(rng.integers(len(ids)))];n=o.name;o.instance_collection=cs[id];counts[id]+=1;rows.append({'oldInstance':n,'newScan':id})
rep={'instances':len(rows),'uniquePhotogrammetryTemplates':len(cs),'counts':counts,'source':'Digital Reality Lab HSRD-100 CC BY 4.0','credit':D['credit'],'layout':'Previous anonymous simulated density-band positions and yaw; no person identity or actual path reconstructed','limits':'Static photographed scan poses; dynamic animation remains future work; optional visitor layer.'};(p/'hsrd-481-crowd-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-488-integrated-crowd-candidate.blend'))
