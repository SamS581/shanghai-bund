"""Use the fitted training-only physical water albedo, interpolated along
the actual capture route. Candidate is dusk-specific; prior day/night material
is unchanged through the mode switch. Same physical IOR and wave geometry."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';fit=json.load(open(p/'water-albedo-499-train/fit-report.json'))['trainingFits'];fit=sorted(fit,key=lambda r:r['z'])
ma=bpy.data.materials['rough Huangpu water'];n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');target=bs.inputs['Base Color'];base=tuple(target.default_value)
geom=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geom.outputs['Position'],sep.inputs[0]);z=n.new('ShaderNodeMath');z.operation='MULTIPLY';z.inputs[1].default_value=-1;l.new(sep.outputs['Y'],z.inputs[0])
rng=n.new('ShaderNodeMapRange');rng.clamp=True;rng.inputs['From Min'].default_value=fit[0]['z'];rng.inputs['From Max'].default_value=fit[-1]['z'];l.new(z.outputs[0],rng.inputs['Value'])
ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.interpolation='LINEAR';rr=ramp.color_ramp;rr.elements[0].position=0;rr.elements[0].color=(*fit[0]['fittedBaseColor'],1);rr.elements[1].position=1;rr.elements[1].color=(*fit[-1]['fittedBaseColor'],1)
for r in fit[1:-1]:
 e=rr.elements.new((r['z']-fit[0]['z'])/(fit[-1]['z']-fit[0]['z']));e.color=(*r['fittedBaseColor'],1)
l.new(rng.outputs[0],ramp.inputs[0]);mix=n.new('ShaderNodeMixRGB');mix.name='Water physical dusk albedo toggle 499';mix.inputs[0].default_value=1.;mix.inputs[1].default_value=base;l.new(ramp.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],target)
print('Dusk albedo fitted from independent training actual renders, no holdout inclusion',flush=True)
