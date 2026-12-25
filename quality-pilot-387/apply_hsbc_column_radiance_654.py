"""Add observed source texture to measured fluted stone; fallback is physical
stone with modeled relief. Do not use a single distorted photo on flat wall."""
import bpy,math,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-front-646';r=json.load(open(d/'portico-fit-647-private.json'));lo=r['shaftBottomY']+.4;hi=r['shaftTopY']-.3
out=[]
for i,X in enumerate(r['columnTopWorldM']):
 o=bpy.data.objects[f'landmark 178407325 part 650 actual measured 24-flute shaft {i}'];me=o.data
 uv=me.uv_layers.new(name='Measured shaft cylindrical surface')
 for f in me.polygons:
  angles=[]
  for li in f.loop_indices:
   v=o.matrix_world@me.vertices[me.loops[li].vertex_index].co;a=math.atan2(-v.y-X[2],v.x-X[0])%(2*math.pi);angles.append(a/(2*math.pi))
  if max(angles)-min(angles)>.5:angles=[a+1 if a<.5 else a for a in angles]
  for j,li in enumerate(f.loop_indices):
   v=o.matrix_world@me.vertices[me.loops[li].vertex_index].co;uv.data[li].uv=(angles[j],(v.z-lo)/(hi-lo))
 ma=me.materials[0].copy();ma.name=f'654 observed measured shaft {i}';me.materials[0]=ma;n=ma.node_tree.nodes;l=ma.node_tree.links;outnode=next(q for q in n if q.type=='OUTPUT_MATERIAL');prev=outnode.inputs['Surface'].links[0].from_socket
 # Use lower base dusk emission, preserving visible 3D shading and flutes.
 v=n.get('650 column dusk observed tone');v.outputs[0].default_value=.35;bs=n.get('Principled BSDF')
 tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(d/f'column-{i}-653-rgba.png'),check_existing=True);tex.image.pack();tex.interpolation='Linear';tex.extension='REPEAT';coord=n.new('ShaderNodeUVMap');coord.uv_map=uv.name;l.new(coord.outputs['UV'],tex.inputs['Vector'])
 # Smooth feathering already in alpha. Observed color remains modest because
 # source resolution varies and stone/shadow edge uncertainty remains.
 em=n.new('ShaderNodeEmission');l.new(tex.outputs['Color'],em.inputs[0]);mode=n.new('ShaderNodeValue');mode.name='654 observed shaft texture dusk';mode.outputs[0].default_value=0.
 mul=n.new('ShaderNodeMath');mul.operation='MULTIPLY';l.new(tex.outputs['Alpha'],mul.inputs[0]);l.new(mode.outputs[0],mul.inputs[1]);mix=n.new('ShaderNodeMixShader');l.new(mul.outputs[0],mix.inputs[0]);l.new(prev,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],outnode.inputs['Surface'])
 out.append({'column':i,'faces':len(me.polygons),'vertices':len(me.vertices)})
print('654',out,flush=True)
if '--save654' in __import__('sys').argv:bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-654-hsbc-column-radiance-candidate.blend'))
