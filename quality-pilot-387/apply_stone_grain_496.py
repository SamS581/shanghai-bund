"""Add bounded native stone microtexture as an optional PBR diffuse multiplier.
Physical normal, roughness, joints, stripes and existing mode-specific
material gains are left unchanged. This is a material detail style, not
claimed to be exact measured color at every world coordinate."""
def build_native_grain():
 import bpy,json
 from pathlib import Path
 p=Path.cwd()/'quality-pilot-387/native-grain-495';r=json.load(open(p/'stone-grain-report.json'));tileX,tileZ=r['tileExtentM'];im=bpy.data.images.load(str(p/'stone-grain-relative.png'),check_existing=True);im.colorspace_settings.name='Non-Color';im.pack()
 knobs=[]
 for ma in bpy.data.materials:
  if not ma.name.startswith('physically tiled paving tile-') or not ma.use_nodes:continue
  n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');target=bs.inputs['Base Color'];old=target.links[0].from_socket
  g=n.new('ShaderNodeNewGeometry');s=n.new('ShaderNodeVectorMath');s.operation='MULTIPLY';s.inputs[1].default_value=(1/tileX,1/tileZ,0);l.new(g.outputs['Position'],s.inputs[0])
  tex=n.new('ShaderNodeTexImage');tex.image=im;tex.extension='REPEAT';tex.interpolation='Linear';l.new(s.outputs[0],tex.inputs['Vector'])
  v=n.new('ShaderNodeVectorMath');v.operation='SCALE';v.inputs['Scale'].default_value=2.0;l.new(tex.outputs['Color'],v.inputs[0])
  m=n.new('ShaderNodeMixRGB');m.name='Native grain diffuse multiplier 496';m.blend_type='MULTIPLY';m.inputs[0].default_value=.75;l.new(old,m.inputs[1]);l.new(v.outputs[0],m.inputs[2]);l.new(m.outputs[0],target);knobs.append(m)
 print('grain material count',len(knobs),flush=True)
 return knobs
knobs=build_native_grain()
