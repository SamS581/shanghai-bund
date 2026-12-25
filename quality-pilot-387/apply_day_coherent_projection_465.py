"""Replace only native day source group with training-coherent exposures; preserve all physical scene
objects, dusk/day modes, fallback and existing exact object-ID mapping.
Private authorized owner source assets referenced locally, never committed."""
import bpy,json,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387';s=(p/'physical_projection_442.py').read_text()
exec(compile(s[s.index('s=(p/'):s.index("E=p/'physical-sources")],'shared_projector','exec'))
D=p/'private-day-sources-454';rows=json.load(open(p/'private-day-coherent-465/manifest.json'))['sources'];vis=json.load(open(D/'visibility-report.json'));old=json.load(open(p/'physical-sources-442-east/visibility-report.json'));assert vis['objectNames']==old['objectNames']
public=[q for q in json.load(open(p/'far-measurement-gate-442/manifest.json'))['sources'] if q['mode']=='day'];assert len(public)==2
group=make_group('day-coherent-private-465',public+rows);count=0
for ma in bpy.data.materials:
 if not ma.name.startswith('407 east day ') or not ma.use_nodes:continue
 for n in ma.node_tree.nodes:
  if n.type=='GROUP' and n.node_tree and 'Observed radiance' in n.outputs and 'Supported weight' in n.outputs:n.node_tree=group;count+=1
assert count>1, count
report={'nativeDayGroupSources':len(rows)+len(public),'privateOwnerTrainingSources':len(rows),'nativePublicDaySources':len(public),'materialsUpdated':count,'limits':'Exact physical visibility and prior owner source mask/pose; daytime sky condition and illumination differ between captures. Novel-position render validation still required.'};(p/'private-day-coherent-465/applied-aggregate.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-465-day-exposure-candidate.blend'))
