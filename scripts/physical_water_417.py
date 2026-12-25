"""Physical river material trial: irregular directional gravity-wave slopes,
fine wind roughening and real scene reflections. No copied shoreline image."""
import bpy,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
m=bpy.data.materials['rough Huangpu water'];n=m.node_tree.nodes;l=m.node_tree.links;bs=n.get('Principled BSDF')
# True scene Fresnel reflection, varied normals rather than uniform blur.
bs.inputs['IOR'].default_value=1.333;bs.inputs['Base Color'].default_value=(.045,.064,.052,1)
coord=n.new('ShaderNodeTexCoord');factor=n.new('ShaderNodeVectorMath');factor.operation='MULTIPLY';factor.inputs[1].default_value=(1.4,.40,1.);l.new(coord.outputs['Object'],factor.inputs[0])
a=n.new('ShaderNodeTexNoise');a.inputs['Scale'].default_value=1.9;a.inputs['Detail'].default_value=2.2;a.inputs['Roughness'].default_value=.65;l.new(factor.outputs[0],a.inputs['Vector'])
b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=.85;b.inputs['Distance'].default_value=.095;l.new(a.outputs['Fac'],b.inputs['Height'])
fine=n.new('ShaderNodeTexNoise');fine.inputs['Scale'].default_value=13.;fine.inputs['Detail'].default_value=2.5;fine.inputs['Roughness'].default_value=.55;l.new(factor.outputs[0],fine.inputs['Vector'])
fb=n.new('ShaderNodeBump');fb.inputs['Strength'].default_value=.70;fb.inputs['Distance'].default_value=.017;l.new(b.outputs['Normal'],fb.inputs['Normal']);l.new(fine.outputs['Fac'],fb.inputs['Height']);l.new(fb.outputs['Normal'],bs.inputs['Normal'])
r=n.new('ShaderNodeMapRange');r.inputs['From Min'].default_value=.12;r.inputs['From Max'].default_value=.86;r.inputs['To Min'].default_value=.075;r.inputs['To Max'].default_value=.18;l.new(a.outputs['Fac'],r.inputs[0]);l.new(r.outputs[0],bs.inputs['Roughness'])
