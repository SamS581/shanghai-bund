"""Multiply the existing physical diffuse by native, de-illuminated detail.
Two test patches only. Mode-independent geometry and existing PBR retained.
"""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';r=[]
for tile in ['tile-07','tile-11']:
 d=p/f'intrinsic-paving-556-{tile}';m=json.load(open(d/'report.json'));ma=bpy.data.materials['physically tiled paving '+tile];n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');target=bs.inputs['Base Color'];old=target.links[0].from_socket;x0,z0,x1,z1=m['boundsXZ']
 G=n.new('ShaderNodeNewGeometry');M=n.new('ShaderNodeVectorMath');M.operation='MULTIPLY';M.inputs[1].default_value=(1/(x1-x0),1/(z1-z0),0);l.new(G.outputs['Position'],M.inputs[0]);A=n.new('ShaderNodeVectorMath');A.operation='ADD';A.inputs[1].default_value=(-x0/(x1-x0),1+z0/(z1-z0),0);l.new(M.outputs[0],A.inputs[0])
 t=n.new('ShaderNodeTexImage');t.name='557 native relative reflectance detail';t.image=bpy.data.images.load(str(d/'intrinsic-detail-filtered.png'));t.image.colorspace_settings.name='Non-Color';t.image.pack();t.extension='CLIP';t.interpolation='Linear';l.new(A.outputs[0],t.inputs[0]);s=n.new('ShaderNodeVectorMath');s.operation='SCALE';s.inputs['Scale'].default_value=2.;l.new(t.outputs['Color'],s.inputs[0]);fac=n.new('ShaderNodeMath');fac.operation='MULTIPLY';fac.inputs[1].default_value=.85;l.new(t.outputs['Alpha'],fac.inputs[0])
 mix=n.new('ShaderNodeMixRGB');mix.name='557 intrinsic stone detail multiplier';mix.blend_type='MULTIPLY';l.new(fac.outputs[0],mix.inputs[0]);l.new(old,mix.inputs[1]);l.new(s.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],target)
 # Do not add photo-derived displacement, only observed relative reflectance.
 r.append({'tile':tile,'nativeTexelM':m['texelM'],'corroboratedAreaM2':m['corroboratedAreaM2']})
(p/'intrinsic-paving-557-applied.json').write_text(json.dumps({'patches':r,'limits':'Test-only relative stone albedo detail, no new normal or lighting assumptions; actual holdout and translated render required.'},indent=2));bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-557-intrinsic-paving-candidate.blend'))
