"""A single independently corroborated longitudinal stone joint family.
Do not invent the uncorroborated orthogonal family or extend beyond observed texture.
"""
import bpy,json,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
r=json.load(open(p/'native-joints-562-report.json'))['tiles'][0];f=r['fits'][0];assert f['accepted'] and f['axis']=='u'
for tile in ['tile-07','tile-11']:
 m=bpy.data.materials['physically tiled paving '+tile];n=m.node_tree.nodes;l=m.node_tree.links
 k=n['557 intrinsic stone detail multiplier'].inputs[0].links[0].from_node
 k.inputs[1].default_value=.85 if tile=='tile-07' else 0.
 if tile!='tile-07':continue
 b=n['Principled BSDF'];geo=n.new('ShaderNodeNewGeometry');dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';theta=r['orientationRadians'];dot.inputs[1].default_value=(math.cos(theta),-math.sin(theta),0);l.new(geo.outputs['Position'],dot.inputs[0])
 def mathnode(op,src,val=None):
  a=n.new('ShaderNodeMath');a.operation=op;l.new(src,a.inputs[0])
  if val is not None:
   if isinstance(val,(int,float)):a.inputs[1].default_value=val
   else:l.new(val,a.inputs[1])
  return a.outputs[0]
 u=mathnode('DIVIDE',dot.outputs['Value'],f['pitchM']);u=mathnode('ADD',u,.5-f['phase']);u=mathnode('FRACT',u);u=mathnode('SUBTRACT',u,.5);u=mathnode('ABSOLUTE',u);u=mathnode('MULTIPLY',u,f['pitchM'])
 # A smooth shallow narrow joint, physical contrast anchored by observed ridge.
 a=n.new('ShaderNodeMapRange');a.name='562 native seam shoulder';a.interpolation_type='SMOOTHSTEP';a.clamp=True;l.new(u,a.inputs['Value']);a.inputs['From Min'].default_value=.006;a.inputs['From Max'].default_value=.022;a.inputs['To Min'].default_value=1.;a.inputs['To Max'].default_value=0.
 mask=mathnode('MULTIPLY',a.outputs['Result'],n['557 native relative reflectance detail'].outputs['Alpha'])
 mix=n.new('ShaderNodeMixRGB');mix.name='562 measured stone joint tint';mix.blend_type='MULTIPLY';mix.inputs[2].default_value=(.67,.67,.67,1);l.new(mask,mix.inputs[0]);l.new(b.inputs['Base Color'].links[0].from_socket,mix.inputs[1]);l.new(mix.outputs[0],b.inputs['Base Color'])
 bump=n.new('ShaderNodeBump');bump.name='562 measured seam shallow recess';bump.invert=True;bump.inputs['Strength'].default_value=.65;bump.inputs['Distance'].default_value=.004;l.new(mask,bump.inputs['Height']);l.new(b.inputs['Normal'].links[0].from_socket,bump.inputs['Normal']);l.new(bump.outputs[0],b.inputs['Normal'])
bpy.context.scene.render.use_persistent_data=False
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-562-joint-candidate.blend'))
