"""Deterministic selected CP835 water material recovery from CP833 packed
scene, without repeating render experiments. Geometry and all other materials
unchanged; use exact selected parameters."""
import bpy
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-water-reflection-1689';O.mkdir(exist_ok=True);s=bpy.context.scene
terrain=bpy.data.objects['1656 continuous graded mapped terrain'];idx=next(i for i,m in enumerate(terrain.data.materials)if m and 'Huangpu water' in m.name);old=terrain.data.materials[idx]
def create(params,name):
 m=old.copy();m.name='1689 physical Huangpu '+name;m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;b=next(x for x in n if x.bl_idname=='ShaderNodeBsdfPrincipled')
 for k in ('Base Color','Roughness','Normal','Metallic','IOR'):
  for li in list(b.inputs[k].links):l.remove(li)
 b.inputs['Base Color'].default_value=(*params['base'],1);b.inputs['Roughness'].default_value=params['rough'];b.inputs['Metallic'].default_value=0.;b.inputs['IOR'].default_value=1.333;b.inputs['Specular IOR Level'].default_value=.5
 g=n.new('ShaderNodeNewGeometry');sc=n.new('ShaderNodeVectorMath');sc.operation='MULTIPLY';sc.inputs[1].default_value=params['stretch'];l.new(g.outputs['Position'],sc.inputs[0])
 prev=None
 for scale,strength,dist in (params['coarse'],params['fine']):
  noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=scale;noise.inputs['Detail'].default_value=2.;noise.inputs['Roughness'].default_value=.48;l.new(sc.outputs['Vector'],noise.inputs[0]);bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=dist;bump.inputs['Strength'].default_value=strength;l.new(noise.outputs['Fac'],bump.inputs['Height'])
  if prev is not None:l.new(prev,bump.inputs['Normal'])
  prev=bump.outputs[0]
 l.new(prev,b.inputs['Normal']);return m

params={'rough':.11,'base':(.027,.039,.046),'coarse':(.6,.18,.075),'fine':(5.2,.28,.017),'stretch':(1.7,.62,1)}
terrain.data.materials[idx]=create(params,'satin-ripple');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-water-satin-1689.blend'))
