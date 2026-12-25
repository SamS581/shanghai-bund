"""Insert inferred source-calibrated dusk color behind real observed dusk
texture, without changing day/night modes, geometry, or actual atlas priority."""
import bpy
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'trade-union-front-689';done=[]
for ma in bpy.data.materials:
 if not ma.use_nodes or not ma.name.startswith('700 '):continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;sw=n.get('700 observed dusk')
 if not sw:continue
 day=next((x for x in n if x.type=='TEX_IMAGE' and x.image and 'day-front-699' in x.image.name),None)
 dusk=next((x for x in n if x.type=='TEX_IMAGE' and x.image and 'front-clean-696' in x.image.name),None)
 if not day or not dusk:continue
 dest=None
 for q in n:
  if q.type!='MIX_SHADER' or not q.inputs[2].is_linked:continue
  em=q.inputs[2].links[0].from_node
  if em.type=='EMISSION' and em.inputs['Color'].is_linked and em.inputs['Color'].links[0].from_node==dusk:dest=q;break
 assert dest and dest.inputs[1].is_linked
 old=dest.inputs[1].links[0].from_socket;im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(d/'inferred-dusk-transfer-712-rgba.png'),check_existing=True);im.image.pack();im.extension='CLIP';l.new(day.inputs['Vector'].links[0].from_socket,im.inputs[0])
 em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs[0]);v=n.new('ShaderNodeMath');v.operation='MULTIPLY';l.new(im.outputs['Alpha'],v.inputs[0]);l.new(sw.outputs[0],v.inputs[1]);mix=n.new('ShaderNodeMixShader');l.new(v.outputs[0],mix.inputs[0]);l.new(old,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],dest.inputs[1]);done.append(ma.name)
print('713 inferred transfer materials',done,flush=True)
