"""Apply training-calibrated RGB reflectance correction *inside physical
paving materials*, not postprocessing. Albedo approximation retains real
microtexture and normal/roughness. Actual heldout test required."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';gain=json.load(open(p/'ground-calibration-446/fit-report.json'))['globalLinearDiffuseGain'];exec(compile((p/'apply_paving_albedo_440.py').read_text(),'albedo440','exec'));set_albedo(True)
materials=set()
for o in bpy.data.objects:
 if not o.name.startswith('photographic paving band '):continue
 mat=o.data.materials[0]
 if mat.name in materials:continue
 materials.add(mat.name);n=mat.node_tree.nodes;l=mat.node_tree.links;bs=n.get('Principled BSDF');src=bs.inputs['Base Color'].links[0].from_socket;mult=n.new('ShaderNodeVectorMath');mult.name='Training-calibrated physical diffuse gain';mult.operation='MULTIPLY';mult.inputs[1].default_value=gain;l.new(src,mult.inputs[0]);limit=n.new('ShaderNodeVectorMath');limit.operation='MINIMUM';limit.inputs[1].default_value=(.85,.85,.85);l.new(mult.outputs[0],limit.inputs[0]);l.new(limit.outputs[0],bs.inputs['Base Color'])
print('calibrated actual physical materials',len(materials),'gain',gain,flush=True)
