"""Reversible native training-only pavement layer on the physical stone PBR,
preserving day gain and physical normal/roughness. Only chosen atlas tiles
added after independent source-level evaluation; actual rendered checks next."""
import bpy,json,numpy as np,sys
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';arg=sys.argv[sys.argv.index('--')+1:];rows=[]
for tile in arg:
 d=Path.cwd()/('corridor-paving-487-'+tile);r=json.load(open(d/'report.json'));o=bpy.data.objects['photographic paving band '+tile];ma=o.data.materials[0];n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');mx=n.get('Daylight physical material toggle 456');gain=n.get('Physical daytime diffuse gain 456')
 target=mx.inputs[1] if mx else bs.inputs['Base Color'];old=target.links[0].from_socket;x0,z0,x1,z1=r['boundsXZ'];u=o.data.uv_layers.new(name='Native corredor UV 487')
 for li in o.data.loops:
  x,y,z=o.data.vertices[li.vertex_index].co;u.data[li.index].uv=((x-x0)/(x1-x0),1-(-y-z0)/(z1-z0))
 uv=n.new('ShaderNodeUVMap');uv.uv_map=u.name;t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(d/'paving-15mm-consensus.png'));t.extension='CLIP';t.image.pack();l.new(uv.outputs[0],t.inputs['Vector']);s=n.new('ShaderNodeVectorMath');s.operation='SCALE';s.inputs['Scale'].default_value=1.12;l.new(t.outputs['Color'],s.inputs[0]);w=n.new('ShaderNodeMath');w.operation='MULTIPLY';w.inputs[1].default_value=.72;l.new(t.outputs['Alpha'],w.inputs[0]);m=n.new('ShaderNodeMixRGB');m.name='Native measured corridor 487';l.new(w.outputs[0],m.inputs[0]);l.new(old,m.inputs[1]);l.new(s.outputs[0],m.inputs[2]);l.new(m.outputs[0],target)
 if gain:l.new(m.outputs[0],gain.inputs[0])
 rows.append({'tile':tile,'observedAreaM2':r['observedAreaM2'],'nativeTexelM':r['texelM']})
(p/'native-corridor-487-applied.json').write_text(json.dumps({'tiles':rows,'limits':'Actual source RGB converted to bounded physical diffuse reflectance; physical roughness/normal retained. Day gain applies after new layer.'},indent=2));bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-487-native-paving-candidate.blend'))
