"""Native overcast daytime north city source projection onto newly added solid
geographic footprints. Preserve original existing bank material IDs.
Day mode only; previous dusk field untouched. Night still estimated."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387';s=(p/'physical_projection_442.py').read_text();exec(compile(s[s.index('s=(p/'):s.index("E=p/'physical-sources")],'shared_projector','exec'));D=p/'north-day-sources-472';rows=json.load(open(D/'manifest.json'))['sources'];vis=json.load(open(D/'visibility-report.json'))
for name,i in vis['objectNames'].items():assert bpy.data.objects[name].pass_index==i
g=make_group('north-day-472',rows)
for ma in bpy.data.materials:
 if not ma.name.startswith('northern physical '):continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');base=out.inputs['Surface'].links[0].from_socket;q=n.new('ShaderNodeGroup');q.node_tree=g;em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(q.outputs['Observed radiance'],em.inputs[0]);v=n.new('ShaderNodeValue');v.name='Northern observed day toggle 472';v.outputs[0].default_value=0.;w=scalar(n,l,'MULTIPLY',q.outputs['Supported weight'],.92);w=scalar(n,l,'MULTIPLY',w,v.outputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(base,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
report={'nativeNorthDaySources':len(rows),'newVisMappedObjects':len(vis['objectNames']),'limits':'Actual training photo and authored exact geometry visibility. Some building shapes and heights inferred. Dusk uses earlier native photographs; night still uses generic physical material.'};(D/'projection-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-476-integrated-candidate.blend'))
