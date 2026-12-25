"""Add a mode-selectable physical diffuse gain, no image postprocess.
Original dusk/night must remain unchanged; day material only at runtime."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';g=json.load(open(p/'day-ground-calibration-456/fit-report.json'))['boundedDiffuseGain']
materials=set()
for o in bpy.data.objects:
 if not o.name.startswith('photographic paving band '):continue
 ma=o.data.materials[0]
 if ma.name in materials:continue
 materials.add(ma.name);n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');source=bs.inputs['Base Color'].links[0].from_socket
 mult=n.new('ShaderNodeVectorMath');mult.name='Physical daytime diffuse gain 456';mult.operation='MULTIPLY';mult.inputs[1].default_value=(1.,1.,1.);l.new(source,mult.inputs[0]);limit=n.new('ShaderNodeVectorMath');limit.name='Physical daylight max albedo 456';limit.operation='MINIMUM';limit.inputs[1].default_value=(.92,.92,.92);l.new(mult.outputs[0],limit.inputs[0]);# Preserve non-day identity by switching between exact source and bounded day gain.
 mix=n.new('ShaderNodeMixRGB');mix.name='Daylight physical material toggle 456';mix.inputs[0].default_value=0.;l.new(source,mix.inputs[1]);l.new(limit.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],bs.inputs['Base Color']);ma['physical_day_gain_456']=g
report={'physicalGroundMaterials':len(materials),'linearDayGain':g,'limits':'Gain disabled at save; turn on day mode only. No new texture claim.'};(p/'day-ground-calibration-456/applied-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-478-integrated-day-ground-candidate.blend'))
