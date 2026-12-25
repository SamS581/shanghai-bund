"""Dusk-only experiment: use the exact prior physical context and remove
legacy uncontrolled northern projector. Overlay fixed, corroborated native
facade pixels on corresponding actual mesh faces; transparent rejected texels.
No geometry change or retouching of reserved photographs."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/geometry-audit-1061/clean-facades-1076';r=json.load(open(p/'report-1076-private.json'));rows=[q for q in r['faces'] if q['qualified']];assert rows
controls=[]
for ma in bpy.data.materials:
 if ma.use_nodes:
  n=ma.node_tree.nodes.get('Northern observed dusk toggle 463')
  if n:controls.append(n)
assert controls
obs=[]
for q in rows:
 O=np.array(q['originM']);U=np.array(q['axisU'])*q['sizeM'][0];V=np.array(q['axisV'])*q['sizeM'][1];N=np.array(q['normalWorld']);O=O+N*.035
 pos=np.array([O,O+U,O+U+V,O+V]);name=f"1077 gated native facade {q['objectId']:03}-{q['face']}"
 me=bpy.data.meshes.new(name);me.from_pydata((pos[:,[0,2,1]]*[1,-1,1]).tolist(),[],[(0,1,2,3)]);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);o['1077 native source face']=q['object'];obs.append(o)
 uv=me.uv_layers.new(name='1077 native UV');uvs=[(0,0),(1,0),(1,1),(0,1)]
 for i,loop in enumerate(me.loops):uv.data[i].uv=uvs[loop.vertex_index]
 ma=bpy.data.materials.new(name);ma.use_nodes=True;me.materials.append(ma);ns=ma.node_tree.nodes;ln=ma.node_tree.links;ns.clear();tex=ns.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(p/q['texture']),check_existing=True);tex.extension='CLIP';uvn=ns.new('ShaderNodeUVMap');uvn.uv_map=uv.name;ln.new(uvn.outputs[0],tex.inputs[0]);emit=ns.new('ShaderNodeEmission');ln.new(tex.outputs['Color'],emit.inputs['Color']);emit.inputs['Strength'].default_value=1.;transparent=ns.new('ShaderNodeBsdfTransparent');mix=ns.new('ShaderNodeMixShader');ln.new(tex.outputs['Alpha'],mix.inputs[0]);ln.new(transparent.outputs[0],mix.inputs[1]);ln.new(emit.outputs[0],mix.inputs[2]);out=ns.new('ShaderNodeOutputMaterial');ln.new(mix.outputs[0],out.inputs[0]);o.visible_shadow=False
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);enabled=mode=='dusk'
 if enabled:
  for n in controls:n.outputs[0].default_value=0.
 for o in obs:o.hide_render=not enabled;o.hide_viewport=not enabled
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1077-public.json').write_text(json.dumps({'qualifiedFixedFaceOverlays':len(obs),'legacyDuskProjectionControlsDisabled':len(controls),'mode':'dusk only','limits':'Strict atlas preserves projection only on semantically corroborated visible source regions, including appearance-only support. Actual render validation pending; unobserved regions retain physical original.'},indent=2));print('1077 facades',len(obs),flush=True)
