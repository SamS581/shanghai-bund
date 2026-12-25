"""Native training south city source projection onto newly added solid
geographic footprints. Preserve original existing bank material IDs.
Dusk native photographic color, day/night fallback modeled explicitly."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387';s=(p/'physical_projection_442.py').read_text();exec(compile(s[s.index('s=(p/'):s.index("E=p/'physical-sources")],'shared_projector','exec'));D=p/'south-spire-sources-474';rows=json.load(open(D/'manifest.json'))['sources'];vis=json.load(open(D/'visibility-report.json'))
for name,i in vis['objectNames'].items():assert bpy.data.objects[name].pass_index==i
g=make_group('south-spire-dusk-474',rows)
for ma in bpy.data.materials:
 if not ma.name.startswith('southern spire physical 474'):continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');base=out.inputs['Surface'].links[0].from_socket;q=n.new('ShaderNodeGroup');q.node_tree=g;em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(q.outputs['Observed radiance'],em.inputs[0]);v=n.new('ShaderNodeValue');v.name='Southern observed dusk toggle 468';v.outputs[0].default_value=1.;w=scalar(n,l,'MULTIPLY',q.outputs['Supported weight'],.92);w=scalar(n,l,'MULTIPLY',w,v.outputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(base,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
report={'nativeSpireDuskSources':len(rows),'newVisMappedObjects':len(vis['objectNames']),'limits':'Actual training photo and authored exact geometry visibility. Some building shapes and heights inferred. Other lighting modes use generic physical material until actual native sources available.'};(D/'projection-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-474-spire-projected-candidate.blend'))
